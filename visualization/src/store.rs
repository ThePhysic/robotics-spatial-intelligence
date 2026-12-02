use anyhow::{bail, ensure, Context, Result};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::{fs::OpenOptions, path::Path};

pub const CHUNK: usize = 128 * 1024;
pub const MAX_SAMPLE: usize = 32 * 1024 * 1024;
pub const SCHEMA: &str = include_str!("../python/p4telemetry/schema.sql");

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub path: String,
    pub kind: Kind,
    pub frame: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Color,
    Depth,
    Pose,
    Points,
    Tracks,
    Scalar,
    Vector,
    State,
    Event,
    Loop,
    Calibration,
}
impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Pose => "pose",
            Self::Points => "points",
            Self::Tracks => "tracks",
            Self::Scalar => "scalar",
            Self::Vector => "vector",
            Self::State => "state",
            Self::Event => "event",
            Self::Loop => "loop",
            Self::Calibration => "calibration",
        }
    }
}
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Header {
    pub seq: i64,
    pub capture_ns: i64,
    pub delivery_ns: i64,
    pub missing: bool,
    pub nbytes: usize,
}
fn header(row: &rusqlite::Row<'_>) -> rusqlite::Result<Header> {
    Ok(Header {
        seq: row.get(0)?,
        capture_ns: row.get(1)?,
        delivery_ns: row.get(2)?,
        missing: row.get(3)?,
        nbytes: row.get(4)?,
    })
}
pub struct Writer {
    db: Connection,
    count: usize,
    bytes: usize,
}
impl Writer {
    pub fn create(path: &Path) -> Result<Self> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("create a new recording at {}", path.display()))?;
        let db = Connection::open(path)?;
        db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA synchronous=FULL; BEGIN IMMEDIATE")?;
        db.execute_batch(SCHEMA)?;
        db.execute_batch("COMMIT")?;
        Ok(Self {
            db,
            count: 0,
            bytes: 0,
        })
    }
    pub fn register(&self, entity: &Entity) -> Result<i64> {
        ensure!(
            !entity.path.is_empty() && entity.path.len() <= 512,
            "invalid entity path"
        );
        self.db.execute(
            "INSERT INTO entities(path,kind,frame) VALUES(?1,?2,?3) ON CONFLICT(path) DO NOTHING",
            params![entity.path, entity.kind.name(), entity.frame],
        )?;
        self.db
            .query_row(
                "SELECT id FROM entities WHERE path=?1 AND kind=?2 AND frame=?3",
                params![entity.path, entity.kind.name(), entity.frame],
                |r| r.get(0),
            )
            .context("entity kind or frame conflict")
    }
    /// Payload is encoded by the named entity kind. None is an explicit missing observation.
    pub fn append(
        &mut self,
        entity: i64,
        capture: i64,
        delivery: i64,
        data: Option<&[u8]>,
    ) -> Result<()> {
        let body = data.unwrap_or_default();
        ensure!(body.len() <= MAX_SAMPLE, "sample exceeds 32 MiB");
        if self.db.is_autocommit() {
            self.db.execute_batch("BEGIN IMMEDIATE")?;
        }
        self.db.execute_batch("SAVEPOINT sample")?;
        let result = (|| -> Result<()> {
            self.db.execute("INSERT INTO samples(entity,capture_ns,delivery_ns,missing,nbytes) VALUES(?1,?2,?3,?4,?5)",params![entity,capture,delivery,data.is_none(),body.len()])?;
            let seq = self.db.last_insert_rowid();
            let mut stmt = self
                .db
                .prepare_cached("INSERT INTO chunks VALUES(?1,?2,?3)")?;
            for (i, piece) in body.chunks(CHUNK).enumerate() {
                stmt.execute(params![seq, i, piece])?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            self.db
                .execute_batch("ROLLBACK TO sample; RELEASE sample")?;
            return Err(err);
        }
        self.db.execute_batch("RELEASE sample")?;
        self.count += 1;
        self.bytes += body.len();
        if self.count >= 128 || self.bytes >= 4 * 1024 * 1024 {
            self.flush()?;
        }
        Ok(())
    }
    pub fn flush(&mut self) -> Result<()> {
        if !self.db.is_autocommit() {
            self.db.execute_batch("COMMIT")?;
        }
        self.count = 0;
        self.bytes = 0;
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        self.flush()?;
        self.db
            .execute("UPDATE meta SET value='complete' WHERE key='state'", [])?;
        self.db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
        Ok(())
    }
}
pub struct Reader {
    db: Connection,
}
impl Reader {
    /// Pin a coherent WAL snapshot across an entire multi-stream seek.
    pub fn consistent<T>(&self, query: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let tx = self.db.unchecked_transaction()?;
        let result = query(self)?;
        tx.commit()?;
        Ok(result)
    }
    pub fn open(path: &Path) -> Result<Self> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.execute_batch("PRAGMA cache_size=-4096; PRAGMA mmap_size=0; PRAGMA query_only=ON")?;
        let app: i64 = db.query_row("PRAGMA application_id", [], |r| r.get(0))?;
        let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        ensure!(
            app == 1345606722 && version == 1,
            "unsupported recording schema"
        );
        Ok(Self { db })
    }
    pub fn complete(&self) -> Result<bool> {
        Ok(self.db.query_row(
            "SELECT value='complete' FROM meta WHERE key='state'",
            [],
            |r| r.get(0),
        )?)
    }
    pub fn revision(&self) -> Result<i64> {
        Ok(self.db.query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }
    pub fn bounds(&self) -> Result<Option<(i64, i64)>> {
        let (a, b): (Option<i64>, Option<i64>) = self.db.query_row(
            "SELECT (SELECT min(capture_ns) FROM samples),(SELECT max(capture_ns) FROM samples)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(a.zip(b))
    }
    pub fn entities(&self) -> Result<Vec<Entity>> {
        let mut stmt = self
            .db
            .prepare("SELECT path,kind,frame FROM entities ORDER BY id LIMIT 10001")?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let kind: String = row.get(1)?;
            out.push(Entity {
                path: row.get(0)?,
                kind: serde_json::from_value(kind.into())?,
                frame: row.get(2)?,
            });
        }
        ensure!(out.len() <= 10000, "entity catalog exceeds 10,000 entries");
        Ok(out)
    }
    pub fn first_common(&self, left: &str, right: &str) -> Result<Option<i64>> {
        Ok(self
            .first_bracket(left, right, i64::MAX, 0)?
            .map(|(t, _, _)| t))
    }
    /// First available estimate with valid reference observations on both sides.
    /// Match the latest-at rule when a producer revises an acquisition timestamp.
    pub fn first_bracket(
        &self,
        left: &str,
        right: &str,
        end: i64,
        gap: i64,
    ) -> Result<Option<(i64, i64, i64)>> {
        let mut stmt = self.db.prepare_cached(
            "WITH ref(id) AS (SELECT id FROM entities WHERE path=?2)
             SELECT a.capture_ns, b.capture_ns, c.capture_ns FROM samples a
             JOIN samples b ON b.seq=(SELECT seq FROM samples WHERE entity=(SELECT id FROM ref) AND capture_ns<=a.capture_ns ORDER BY capture_ns DESC,seq DESC LIMIT 1)
             JOIN samples c ON c.seq=(SELECT max(seq) FROM samples WHERE entity=(SELECT id FROM ref) AND capture_ns=(SELECT min(capture_ns) FROM samples WHERE entity=(SELECT id FROM ref) AND capture_ns>=a.capture_ns))
             WHERE a.entity=(SELECT id FROM entities WHERE path=?1)
             AND a.capture_ns BETWEEN (SELECT min(capture_ns) FROM samples WHERE entity=(SELECT id FROM ref)) AND ?3
             AND a.seq=(SELECT max(seq) FROM samples WHERE entity=a.entity AND capture_ns=a.capture_ns)
             AND a.missing=0 AND b.missing=0 AND c.missing=0 AND c.capture_ns-b.capture_ns<=?4
             ORDER BY a.capture_ns,a.seq LIMIT 1")?;
        Ok(stmt
            .query_row(params![left, right, end, gap], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .optional()?)
    }
    pub fn missing_between(&self, path: &str, start: i64, end: i64) -> Result<bool> {
        Ok(self.db.prepare_cached("SELECT EXISTS(SELECT 1 FROM samples WHERE entity=(SELECT id FROM entities WHERE path=?1) AND capture_ns>?2 AND capture_ns<?3 AND missing=1)")?
            .query_row(params![path,start,end], |r| r.get(0))?)
    }
    pub fn latest(&self, path: &str, time: i64) -> Result<Option<Header>> {
        let mut stmt=self.db.prepare_cached("SELECT seq,capture_ns,delivery_ns,missing,nbytes FROM samples WHERE entity=(SELECT id FROM entities WHERE path=?1) AND capture_ns<=?2 ORDER BY capture_ns DESC,seq DESC LIMIT 1")?;
        Ok(stmt.query_row(params![path, time], header).optional()?)
    }
    pub fn by_seq(&self, path: &str, seq: i64) -> Result<Option<Header>> {
        let mut stmt = self.db.prepare_cached("SELECT seq,capture_ns,delivery_ns,missing,nbytes FROM samples WHERE seq=?2 AND entity=(SELECT id FROM entities WHERE path=?1)")?;
        Ok(stmt.query_row(params![path, seq], header).optional()?)
    }
    pub fn range(&self, path: &str, start: i64, end: i64, limit: usize) -> Result<Vec<Header>> {
        ensure!(limit <= 65536, "limit exceeds 65536");
        let mut stmt=self.db.prepare_cached("SELECT seq,capture_ns,delivery_ns,missing,nbytes FROM samples WHERE entity=(SELECT id FROM entities WHERE path=?1) AND capture_ns BETWEEN ?2 AND ?3 ORDER BY capture_ns,seq LIMIT ?4")?;
        let rows = stmt
            .query_map(params![path, start, end, limit], header)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
    /// One indexed lookup per display column, submitted as a single bounded query.
    pub fn sampled(&self, path: &str, start: i64, end: i64, n: usize) -> Result<Vec<Header>> {
        ensure!((2..=4096).contains(&n), "invalid sampling budget");
        let time: Vec<i64> = (0..n)
            .map(|i| {
                (start as i128 + (end as i128 - start as i128) * i as i128 / (n - 1) as i128) as i64
            })
            .collect();
        let mut stmt=self.db.prepare_cached("SELECT seq,capture_ns,delivery_ns,missing,nbytes FROM samples WHERE capture_ns>=?3 AND seq IN (SELECT (SELECT seq FROM samples WHERE entity=(SELECT id FROM entities WHERE path=?1) AND capture_ns<=ticks.value ORDER BY capture_ns DESC,seq DESC LIMIT 1) FROM json_each(?2) ticks) ORDER BY capture_ns,seq")?;
        let rows = stmt
            .query_map(params![path, serde_json::to_string(&time)?, start], header)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
    /// Keyset pagination retains duplicate timestamps at a page boundary.
    pub fn page(
        &self,
        path: &str,
        after: (i64, i64),
        end: i64,
        limit: usize,
    ) -> Result<Vec<Header>> {
        ensure!(limit <= 65536, "limit exceeds 65536");
        let mut stmt=self.db.prepare_cached("SELECT seq,capture_ns,delivery_ns,missing,nbytes FROM samples WHERE entity=(SELECT id FROM entities WHERE path=?1) AND (capture_ns,seq)>(?2,?3) AND capture_ns<=?4 ORDER BY capture_ns,seq LIMIT ?5")?;
        let rows = stmt
            .query_map(params![path, after.0, after.1, end, limit], header)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
    pub fn read(&self, h: Header) -> Result<Vec<u8>> {
        ensure!(h.nbytes <= MAX_SAMPLE, "oversize payload");
        let mut stmt = self
            .db
            .prepare_cached("SELECT part,body FROM chunks WHERE seq=?1 ORDER BY part")?;
        let mut rows = stmt.query([h.seq])?;
        let mut out = Vec::with_capacity(h.nbytes);
        let mut index = 0;
        while let Some(r) = rows.next()? {
            let part: usize = r.get(0)?;
            let data = r.get_ref(1)?.as_blob()?;
            ensure!(
                part == index && data.len() <= CHUNK && out.len() + data.len() <= h.nbytes,
                "bad recording chunk"
            );
            out.extend_from_slice(data);
            index += 1;
        }
        if out.len() != h.nbytes || (h.missing && h.nbytes != 0) {
            bail!("incomplete or invalid sample {}", h.seq)
        }
        Ok(out)
    }
    pub fn json(&self, path: &str, t: i64) -> Result<Option<serde_json::Value>> {
        match self.latest(path, t)? {
            Some(h) if !h.missing => Ok(Some(serde_json::from_slice(&self.read(h)?)?)),
            _ => Ok(None),
        }
    }
}
