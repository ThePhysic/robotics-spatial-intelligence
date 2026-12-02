use anyhow::{bail, Context, Result};
use p4_telemetry::{
    pack::pack,
    sdk::Observation,
    store::{Entity, Kind, Reader, Writer},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Read},
    path::PathBuf,
};

#[derive(Deserialize)]
struct Message {
    entity: Entity,
    capture_ns: i64,
    delivery_ns: i64,
    data: Option<Value>,
}
impl Message {
    fn append(self, w: &mut Writer) -> Result<()> {
        let Self {
            entity,
            capture_ns,
            delivery_ns,
            data,
        } = self;
        let mut log = |observation| {
            w.log(
                &entity.path,
                &entity.frame,
                capture_ns,
                delivery_ns,
                observation,
            )
        };
        let Some(data) = data else {
            return log(Observation::Missing(entity.kind));
        };
        match entity.kind {
            Kind::Pose => log(Observation::Pose(serde_json::from_value(data)?)),
            Kind::Scalar => log(Observation::Scalar(serde_json::from_value(data)?)),
            Kind::Vector => w.log(
                &entity.path,
                &entity.frame,
                capture_ns,
                delivery_ns,
                Observation::Vector(&serde_json::from_value::<Vec<f64>>(data)?),
            ),
            Kind::Points => w.log(
                &entity.path,
                &entity.frame,
                capture_ns,
                delivery_ns,
                Observation::Points(&serde_json::from_value::<Vec<[f32; 3]>>(data)?),
            ),
            Kind::Color | Kind::Depth => bail!("use the binary Writer interface for images"),
            _ => {
                let id = w.register(&entity)?;
                w.append(
                    id,
                    capture_ns,
                    delivery_ns,
                    Some(&serde_json::to_vec(&data)?),
                )
            }
        }
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cmd = args
        .next()
        .context("usage: p4 pack|inspect|seek|serve|live ...")?;
    let file = PathBuf::from(args.next().context("expected path")?);
    match cmd.as_str() {
        "pack" => pack(
            &file,
            &PathBuf::from(args.next().context("expected output recording")?),
        ),
        "serve" => {
            p4_telemetry::web::serve(&file, args.next().as_deref().unwrap_or("8754").parse()?)
        }
        "inspect" => {
            let r = Reader::open(&file)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &json!({"complete":r.complete()?,"bounds":r.bounds()?,"entities":r.entities()?})
                )?
            );
            Ok(())
        }
        "seek" => {
            let entity = args.next().context("entity")?;
            let t = args.next().context("capture ns")?.parse()?;
            let r = Reader::open(&file)?;
            let h = r.latest(&entity, t)?;
            let value = if let Some(h) = h.filter(|h| !h.missing) {
                serde_json::from_slice::<Value>(&r.read(h)?).unwrap_or(Value::Null)
            } else {
                Value::Null
            };
            println!("{}", json!({"header":h,"data":value}));
            Ok(())
        }
        "live" => {
            let mut w = Writer::create(&file)?;
            let mut input = io::stdin().lock();
            let mut line = String::new();
            loop {
                line.clear();
                let limit = p4_telemetry::store::MAX_SAMPLE + 4096;
                let n = Read::by_ref(&mut input)
                    .take(limit as u64 + 1)
                    .read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                anyhow::ensure!(n <= limit, "live message exceeds budget");
                let msg: Message = serde_json::from_str(&line)?;
                msg.append(&mut w)?;
                w.flush()?;
            }
            w.finish()
        }
        _ => bail!("unknown p4 command: {cmd}"),
    }
}
