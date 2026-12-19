//! The headless training runs in the checkpoint folder, for the lab's Runs tab: `train_rubiks`
//! writes one JSON record per iteration to `<save>.iterations.jsonl` and snapshots
//! `<save>_iter<NNNN>.safetensors`. Read-only; a run in progress rewrites its records whole after
//! every iteration, so every read sees a complete file.

use std::path::Path;
use std::time::UNIX_EPOCH;

use serde_json::{Value, json};

use crate::checkpoints;

const RECORDS: &str = ".iterations.jsonl";

/// With an empty `name`: `{"runs": [{"name", "modified"}]}`, newest first (`modified` in seconds
/// since the Unix epoch). Otherwise run `name`: `{"name", "modified", "records", "snapshots"}`
/// with each record cut to what the charts show (see [`slim`]) and the snapshot iterations.
pub fn runs_json(name: &str) -> String {
    let dir = checkpoints::dir();
    if name.is_empty() {
        let mut runs: Vec<(String, u64)> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let file = entry.file_name().into_string().ok()?;
                Some((file.strip_suffix(RECORDS)?.to_string(), modified(&entry.path())))
            })
            .collect();
        runs.sort_by(|a, b| b.1.cmp(&a.1));
        let runs: Vec<Value> = runs.into_iter().map(|(name, modified)| json!({ "name": name, "modified": modified })).collect();
        return json!({ "runs": runs }).to_string();
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')) || name.starts_with('.') {
        return json!({ "error": "invalid run name" }).to_string();
    }
    let path = dir.join(format!("{name}{RECORDS}"));
    let records: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .map(|record| slim(&record))
        .collect();
    let prefix = format!("{name}_iter");
    let mut snapshots: Vec<u64> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let file = entry.file_name().into_string().ok()?;
            file.strip_prefix(&prefix)?.strip_suffix(checkpoints::EXTENSION)?.parse().ok()
        })
        .collect();
    snapshots.sort_unstable();
    json!({ "name": name, "modified": modified(&path), "records": records, "snapshots": snapshots }).to_string()
}

fn modified(path: &Path) -> u64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

/// One iteration record cut to the charted values: a long run has thousands of iterations, and
/// its full records (per-depth tables) would be megabytes per refresh.
fn slim(r: &Value) -> Value {
    let sum = |v: &Value| v.as_array().map_or(0, |a| a.iter().filter_map(Value::as_u64).sum::<u64>());
    let beam = &r["beam"];
    json!({
        "iteration": r["iteration"],
        "train_secs": r["train_secs"],
        "wall_secs": r["wall_secs"],
        "learning_rate": r["learning_rate"],
        "policy_kl": r["policy_kl"],
        "value_loss": r["value_loss"],
        "buffer": r["buffer"],
        "self_play_score": r["self_play"]["score"],
        "self_play_games": r["self_play"]["games"],
        "eval_score": r["eval"]["score"],
        "beam": if beam.is_object() {
            json!({
                "width": beam["width"],
                "first_depth": beam["first_depth"],
                "depths": beam["reached"].as_array().map_or(0, Vec::len),
                "cubes": sum(&beam["reached"]),
                "solved": sum(&beam["solved"]),
                "positions": beam["positions"],
                "secs": beam["secs"],
            })
        } else {
            Value::Null
        },
        "bench": r["bench"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slim_keeps_the_charted_values() {
        let record = json!({
            "iteration": 3, "train_secs": 360.0, "wall_secs": 400.0, "learning_rate": 1e-4,
            "policy_kl": 0.3, "value_loss": 0.01, "buffer": 500_000,
            "self_play": { "score": 10.5, "games": 56, "reached": [56] },
            "beam": { "width": 84, "first_depth": 15, "reached": [10, 12], "solved": [9, 7], "positions": 500, "secs": 89.0 },
            "bench": { "widths": [8, 16], "solved": [98, 203], "cubes": 300 },
        });
        let slim = slim(&record);
        assert_eq!(slim["beam"]["cubes"], 22);
        assert_eq!(slim["beam"]["solved"], 16);
        assert_eq!(slim["beam"]["depths"], 2);
        assert_eq!(slim["bench"]["solved"][1], 203);
        assert_eq!(slim["self_play_score"], 10.5);
        assert!(slim["eval_score"].is_null());
    }
}
