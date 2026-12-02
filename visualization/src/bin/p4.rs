use anyhow::{bail, Context, Result};
use p4_telemetry::{
    pack::pack,
    store::{Entity, Reader, Writer},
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
                let id = w.register(&msg.entity)?;
                anyhow::ensure!(
                    !matches!(
                        msg.entity.kind,
                        p4_telemetry::store::Kind::Color | p4_telemetry::store::Kind::Depth
                    ),
                    "use the binary Writer interface for images"
                );
                let encoded = msg.data.map(|v| serde_json::to_vec(&v)).transpose()?;
                w.append(id, msg.capture_ns, msg.delivery_ns, encoded.as_deref())?;
                w.flush()?;
            }
            w.finish()
        }
        _ => bail!("unknown p4 command: {cmd}"),
    }
}
