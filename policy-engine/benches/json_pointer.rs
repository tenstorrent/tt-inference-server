// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

//! Micro-benchmark for the one operation that touches every enhanced request:
//! find the `prompt` string in a JSON body and splice a new one in.
//!
//! The interesting comparison is against the obvious alternative, parsing the
//! whole body into a DOM and serializing it back, which is what makes large
//! image-to-video requests (tens of MB of base64 next to a short prompt) costly.
//!
//! Run: `cargo bench --bench json_pointer`

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use policy_engine::json_pointer::{Pointer, StringLookup, locate_string, splice_string};

fn body(blob_bytes: usize) -> String {
    let blob = "QUJD".repeat(blob_bytes / 4);
    format!(
        r#"{{"model":"wan2.2","image_prompts":[{{"image":"{blob}","frame_pos":0}}],"num_inference_steps":12,"seed":7,"prompt":"a cat on a skateboard"}}"#
    )
}

const REPLACEMENT: &str = "A fluffy tabby cat rides a skateboard down a sunlit boulevard, soft golden light, shallow depth of field, the camera tracks smoothly alongside.";

fn splice_prompt(c: &mut Criterion) {
    let ptr = Pointer::parse("/prompt").unwrap();
    let mut group = c.benchmark_group("replace_prompt");
    for (label, size) in [
        ("small_0KB", 0usize),
        ("100KB", 100_000),
        ("8MB", 8_000_000),
        ("30MB", 30_000_000),
    ] {
        let doc = body(size);
        group.throughput(Throughput::Bytes(doc.len() as u64));
        group.bench_with_input(
            BenchmarkId::new("locate_and_splice", label),
            &doc,
            |b, doc| {
                b.iter(|| {
                    let StringLookup::Found(field) =
                        locate_string(black_box(doc.as_bytes()), &ptr).unwrap()
                    else {
                        unreachable!()
                    };
                    black_box(splice_string(doc.as_bytes(), &field, REPLACEMENT))
                })
            },
        );
        // The naive way: parse everything, edit, serialize everything.
        group.bench_with_input(BenchmarkId::new("dom_roundtrip", label), &doc, |b, doc| {
            b.iter(|| {
                let mut v: serde_json::Value = serde_json::from_str(black_box(doc)).unwrap();
                v["prompt"] = serde_json::Value::String(REPLACEMENT.to_string());
                black_box(serde_json::to_vec(&v).unwrap())
            })
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = splice_prompt
}
criterion_main!(benches);
