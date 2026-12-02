use crate::store::{Entity, Kind, Writer};
use anyhow::{ensure, Result};
use serde_json::to_vec;
/// Map poses are parent_from_child; positions in metres, quaternion in xyzw order.
pub enum Observation<'a> {
    Rgb(&'a [u8]),
    Depth(&'a [u8]),
    Pose([f64; 7]),
    Points(&'a [[f32; 3]]),
    Scalar(f64),
    Vector(&'a [f64]),
    Missing(Kind),
}
impl Writer {
    pub fn log(
        &mut self,
        path: &str,
        frame: &str,
        capture: i64,
        delivery: i64,
        value: Observation<'_>,
    ) -> Result<()> {
        let owned: Vec<u8>;
        let (kind, data) = match value {
            Observation::Rgb(b) => (Kind::Color, Some(b)),
            Observation::Depth(b) => (Kind::Depth, Some(b)),
            Observation::Missing(k) => (k, None),
            Observation::Pose(a) => {
                ensure!(
                    a.iter().all(|x| x.is_finite())
                        && (a[3..].iter().map(|x| x * x).sum::<f64>().sqrt() - 1.).abs() <= 1e-4,
                    "invalid pose"
                );
                owned = to_vec(&a)?;
                (Kind::Pose, Some(owned.as_slice()))
            }
            Observation::Points(a) => {
                ensure!(a.iter().flatten().all(|x| x.is_finite()), "invalid points");
                owned = to_vec(a)?;
                (Kind::Points, Some(owned.as_slice()))
            }
            Observation::Scalar(x) => {
                ensure!(x.is_finite(), "invalid scalar");
                owned = to_vec(&x)?;
                (Kind::Scalar, Some(owned.as_slice()))
            }
            Observation::Vector(a) => {
                ensure!(a.iter().all(|x| x.is_finite()), "invalid vector");
                owned = to_vec(a)?;
                (Kind::Vector, Some(owned.as_slice()))
            }
        };
        let id = self.register(&Entity {
            path: path.into(),
            kind,
            frame: frame.into(),
        })?;
        self.append(id, capture, delivery, data)
    }
}
