//! Exact integer scoring of tree ensembles and linear models, and the map
//! from a score to a probability.
//!
//! A tree ensemble is the node arrays of `dau_ml.golden.IntegerEnsemble`:
//! per tree, each node's `feature`, `threshold`, `left` and `right` child
//! and `leaf` value, numbered as the source library numbers them, a leaf
//! pointing to itself, so `depth` steps from the root reach a leaf in every
//! tree. A row goes left at a node when `row[feature] < threshold`, and its
//! margin is `base` plus the leaves it reaches, an exact integer sum.

/// Rows walked together, a tree at a time, so the walks of different rows
/// overlap.
const BLOCK: usize = 64;

#[derive(Clone, Copy, Debug)]
struct Node {
    threshold: i64,
    feature: u32,
    left: u32,
    right: u32,
}

/// A tree ensemble over integer features.
#[derive(Clone, Debug)]
pub struct TreeEnsemble {
    nodes: Vec<Node>,
    leaf: Vec<i64>,
    width: usize,
    base: i64,
    depth: usize,
}

fn shape_error(name: &str) -> String {
    format!("{name} must have one row per tree, each as long as the others")
}

impl TreeEnsemble {
    /// The ensemble from its `(trees, nodes)` node arrays. Every array must
    /// have the same shape, and every child must be a node of its tree.
    pub fn new(
        feature: &[Vec<i64>],
        threshold: &[Vec<i64>],
        left: &[Vec<i64>],
        right: &[Vec<i64>],
        leaf: &[Vec<i64>],
        base: i64,
        depth: usize,
    ) -> Result<Self, String> {
        let width = feature.first().map_or(0, Vec::len);
        if width == 0 {
            return Err("a tree ensemble needs at least one tree of at least one node".into());
        }
        for (name, table) in [
            ("feature", feature),
            ("threshold", threshold),
            ("left", left),
            ("right", right),
            ("leaf", leaf),
        ] {
            if table.len() != feature.len() || table.iter().any(|row| row.len() != width) {
                return Err(shape_error(name));
            }
        }
        let index = |value: i64, name: &str, limit: usize| {
            u32::try_from(value)
                .ok()
                .filter(|&value| (value as usize) < limit)
                .ok_or_else(|| format!("a node's {name} {value} is outside [0, {limit})"))
        };
        let mut nodes = Vec::with_capacity(feature.len() * width);
        for t in 0..feature.len() {
            for n in 0..width {
                nodes.push(Node {
                    threshold: threshold[t][n],
                    feature: index(feature[t][n], "feature", u32::MAX as usize)?,
                    left: index(left[t][n], "left child", width)?,
                    right: index(right[t][n], "right child", width)?,
                });
            }
        }
        Ok(TreeEnsemble {
            nodes,
            leaf: leaf.concat(),
            width,
            base,
            depth,
        })
    }

    /// The number of feature columns a row must have: one past the largest
    /// feature any node reads.
    pub fn features(&self) -> usize {
        self.nodes
            .iter()
            .map(|node| node.feature as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// Each row's margin, `columns` holding one slice per feature, each as
    /// long as `out`.
    pub fn margins(&self, columns: &[&[i64]], out: &mut [i64]) {
        assert!(
            columns.len() >= self.features(),
            "a row has fewer columns than the ensemble reads"
        );
        let trees = self.nodes.len() / self.width;
        for (block, margins) in out.chunks_mut(BLOCK).enumerate() {
            let start = block * BLOCK;
            margins.fill(self.base);
            let mut at = [0u32; BLOCK];
            for t in 0..trees {
                let nodes = &self.nodes[t * self.width..(t + 1) * self.width];
                let at = &mut at[..margins.len()];
                at.fill(0);
                for _ in 0..self.depth {
                    for (row, n) in at.iter_mut().enumerate() {
                        let node = nodes[*n as usize];
                        let value = columns[node.feature as usize][start + row];
                        *n = if value < node.threshold {
                            node.left
                        } else {
                            node.right
                        };
                    }
                }
                let leaf = &self.leaf[t * self.width..(t + 1) * self.width];
                for (margin, n) in margins.iter_mut().zip(at.iter()) {
                    *margin += leaf[*n as usize];
                }
            }
        }
    }
}

/// How a margin `m` maps to the model's output: `x` is `m / 2**frac_bits /
/// divisor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    /// The sigmoid of `x`: a boosted classifier's probability.
    Logistic,
    /// `x` itself: a regressor's prediction, or a random forest's averaged
    /// probability.
    Identity,
    /// `-2**-x`: an isolation forest's anomaly score.
    Isolation,
}

impl Link {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "logistic" => Ok(Link::Logistic),
            "identity" => Ok(Link::Identity),
            "isolation" => Ok(Link::Isolation),
            _ => Err(format!(
                "a link is logistic, identity or isolation, not {name:?}"
            )),
        }
    }
}

/// An isotonic calibration: the probability is linear between the knots
/// `(x, y)`, `x` increasing and in the margin's units over `2**frac_bits`,
/// and the end knot's value past either end.
#[derive(Clone, Debug)]
pub struct Isotonic {
    x: Vec<f64>,
    y: Vec<f64>,
    frac_bits: i32,
}

impl Isotonic {
    pub fn new(x: Vec<f64>, y: Vec<f64>, frac_bits: i32) -> Result<Self, String> {
        if x.is_empty() || x.len() != y.len() {
            return Err("a calibrator has at least one knot, and as many x as y".into());
        }
        if x.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("a calibrator's knots must be in increasing x".into());
        }
        Ok(Isotonic { x, y, frac_bits })
    }

    fn value(&self, x: f64) -> f64 {
        let last = self.x.len() - 1;
        if x <= self.x[0] {
            return self.y[0];
        }
        if x >= self.x[last] {
            return self.y[last];
        }
        // the knot at or below x, then the line from it to the next
        let j = self.x.partition_point(|&knot| knot <= x) - 1;
        if x == self.x[j] {
            return self.y[j];
        }
        let slope = (self.y[j + 1] - self.y[j]) / (self.x[j + 1] - self.x[j]);
        slope * (x - self.x[j]) + self.y[j]
    }
}

/// What a tree ensemble's margin maps to: its link, or a calibration.
#[derive(Clone, Debug)]
pub enum TreeOutput {
    Link {
        link: Link,
        frac_bits: i32,
        divisor: f64,
    },
    Calibrated(Isotonic),
}

impl TreeOutput {
    /// The model's output for `margin`. It never falls as the margin rises,
    /// so a bound on it is one bound on the margin.
    pub fn probability(&self, margin: i64) -> f64 {
        match self {
            TreeOutput::Link {
                link,
                frac_bits,
                divisor,
            } => {
                let x = margin as f64 / 2f64.powi(*frac_bits) / divisor;
                match link {
                    Link::Logistic => 1.0 / (1.0 + (-x).exp()),
                    Link::Identity => x,
                    Link::Isolation => -(2f64.powf(-x)),
                }
            }
            TreeOutput::Calibrated(isotonic) => {
                isotonic.value(margin as f64 / 2f64.powi(isotonic.frac_bits))
            }
        }
    }
}

/// The logistic function of `score / 2**frac_bits`, computed as
/// `exp(-log(1 + exp(-x)))` so it stays finite far from zero.
pub fn logistic(score: i64, frac_bits: i32) -> f64 {
    let y = -(score as f64 / 2f64.powi(frac_bits));
    // log(exp(0) + exp(y)), the larger term taken out
    let log_sum = if y == 0.0 {
        std::f64::consts::LN_2
    } else if y < 0.0 {
        y.exp().ln_1p()
    } else {
        y + (-y).exp().ln_1p()
    };
    (-log_sum).exp()
}

/// What a linear model writes per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearOp {
    /// Vector 0's score.
    Score,
    /// The index of the vector with the largest score, the lowest on ties.
    Argmax,
}

/// Weight vectors over unsigned features: a row's score against vector `v`
/// is `bias[v] + sum((row[f] + offset) * weights[v][f])`, exact.
#[derive(Clone, Debug)]
pub struct LinearModel {
    weights: Vec<Vec<i64>>,
    bias: Vec<i64>,
    offset: i64,
    feature_bits: u32,
    op: LinearOp,
}

impl LinearModel {
    /// The model, each feature staged `offset` higher and then required to
    /// lie in `[0, 2**feature_bits)`.
    pub fn new(
        weights: Vec<Vec<i64>>,
        bias: Vec<i64>,
        offset: i64,
        feature_bits: u32,
        op: LinearOp,
    ) -> Result<Self, String> {
        let features = weights.first().map_or(0, Vec::len);
        if weights.is_empty()
            || features == 0
            || weights.iter().any(|row| row.len() != features)
            || bias.len() != weights.len()
        {
            return Err(
                "a linear model has one bias per weight vector, and vectors of one length".into(),
            );
        }
        Ok(LinearModel {
            weights,
            bias,
            offset,
            feature_bits,
            op,
        })
    }

    pub fn features(&self) -> usize {
        self.weights[0].len()
    }

    /// What the model writes for `row`: vector 0's score or the best
    /// vector's index. A feature that does not fit once staged is an error.
    pub fn value(&self, row: &[i64]) -> Result<i64, String> {
        let fits = |value: &i64| {
            value
                .checked_add(self.offset)
                .is_some_and(|staged| staged >= 0 && staged >> self.feature_bits == 0)
        };
        if !row.iter().all(fits) {
            return Err(format!(
                "a column staged {} higher does not fit {} unsigned bits",
                self.offset, self.feature_bits
            ));
        }
        let score = |v: usize| {
            self.bias[v]
                + self.weights[v]
                    .iter()
                    .zip(row)
                    .map(|(w, x)| w * (x + self.offset))
                    .sum::<i64>()
        };
        Ok(match self.op {
            LinearOp::Score => score(0),
            LinearOp::Argmax => {
                let mut best = (0, score(0));
                for v in 1..self.weights.len() {
                    let s = score(v);
                    if s > best.1 {
                        best = (v, s);
                    }
                }
                best.0 as i64
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two trees over two features: tree 0 splits on feature 0 at 5, tree
    /// 1 on feature 1 at 3 and then, on the right, on feature 0 at 9.
    fn ensemble() -> TreeEnsemble {
        TreeEnsemble::new(
            &[vec![0, 0, 0, 0, 0], vec![1, 0, 0, 0, 0]],
            &[vec![5, 0, 0, 0, 0], vec![3, 0, 9, 0, 0]],
            &[vec![1, 1, 2, 3, 4], vec![1, 1, 3, 3, 4]],
            &[vec![2, 1, 2, 3, 4], vec![2, 1, 4, 3, 4]],
            &[vec![0, -10, 20, 0, 0], vec![0, 1, 0, 2, 4]],
            100,
            2,
        )
        .unwrap()
    }

    #[test]
    fn margins_add_the_leaves_reached() {
        let f0 = [4, 5, 9, 10];
        let f1 = [2, 3, 3, 7];
        let mut out = [0; 4];
        ensemble().margins(&[&f0, &f1], &mut out);
        assert_eq!(
            out,
            [100 - 10 + 1, 100 + 20 + 2, 100 + 20 + 4, 100 + 20 + 4]
        );
        assert_eq!(ensemble().features(), 2);
    }

    #[test]
    fn margins_cover_more_than_one_block() {
        let f0: Vec<i64> = (0..200).map(|i| i % 12).collect();
        let f1: Vec<i64> = (0..200).map(|i| i % 5).collect();
        let mut out = vec![0; 200];
        ensemble().margins(&[&f0, &f1], &mut out);
        for i in 0..200 {
            let mut one = [0];
            ensemble().margins(&[&f0[i..=i], &f1[i..=i]], &mut one);
            assert_eq!(out[i], one[0]);
        }
    }

    #[test]
    fn a_child_outside_its_tree_is_an_error() {
        let error = TreeEnsemble::new(
            &[vec![0]],
            &[vec![0]],
            &[vec![1]],
            &[vec![0]],
            &[vec![0]],
            0,
            1,
        )
        .unwrap_err();
        assert!(error.contains("left child"), "{error}");
    }

    #[test]
    fn links_map_the_margin() {
        let link = |link, divisor| TreeOutput::Link {
            link,
            frac_bits: 2,
            divisor,
        };
        assert_eq!(link(Link::Logistic, 1.0).probability(0), 0.5);
        assert_eq!(link(Link::Identity, 2.0).probability(12), 1.5);
        assert_eq!(link(Link::Isolation, 1.0).probability(4), -0.5);
    }

    #[test]
    fn isotonic_interpolates_and_clips() {
        let output = TreeOutput::Calibrated(
            Isotonic::new(vec![0.0, 1.0, 3.0], vec![0.0, 0.5, 1.0], 1).unwrap(),
        );
        let values: Vec<f64> = [-4, 0, 1, 2, 4, 6, 9]
            .iter()
            .map(|&m| output.probability(m))
            .collect();
        assert_eq!(values, [0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0]);
    }

    #[test]
    fn logistic_is_finite_far_from_zero() {
        assert_eq!(logistic(0, 0), 0.5);
        assert_eq!(logistic(i64::MIN / 2, 0), 0.0);
        assert_eq!(logistic(i64::MAX / 2, 0), 1.0);
        assert!((logistic(1 << 16, 16) - 1.0 / (1.0 + (-1f64).exp())).abs() < 1e-15);
    }

    #[test]
    fn linear_values_are_exact() {
        let model = LinearModel::new(
            vec![vec![2, -1], vec![1, 1]],
            vec![5, 0],
            1,
            16,
            LinearOp::Score,
        )
        .unwrap();
        assert_eq!(model.value(&[3, 4]), Ok(5 + 2 * 4 - 5));
        let model = LinearModel::new(
            vec![vec![2, -1], vec![1, 1]],
            vec![5, 0],
            0,
            16,
            LinearOp::Argmax,
        )
        .unwrap();
        assert_eq!(model.value(&[0, 5]), Ok(1));
        assert_eq!(model.value(&[1, 3]), Ok(0));
        assert!(model
            .value(&[-1, 0])
            .unwrap_err()
            .contains("16 unsigned bits"));
    }
}
