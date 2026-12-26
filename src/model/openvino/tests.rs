use super::*;

#[test]
fn selected_model_source_hash_is_checked() {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/models/sentence-model.safetensors");
    assert!(vocabulary(&source, &"0".repeat(64)).is_err());
}

#[test]
#[ignore = "requires local GPU/NPU and pinned runtime; set YANLIU_MODEL_DIR and YANLIU_TEST_DEVICE"]
fn actual_accelerator_matches_cpu_candidate_scores() {
    let dir = std::env::var_os("YANLIU_MODEL_DIR")
        .expect("set YANLIU_MODEL_DIR to a yanliu-tree-ir-v2 export");
    let source = PathBuf::from(dir).join("sentence-model.safetensors");
    let runtime = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/runtime");
    let device = std::env::var("YANLIU_TEST_DEVICE").expect("set YANLIU_TEST_DEVICE=gpu or npu");
    let mut ranker = Ranker::load(&source, &runtime, &device).unwrap();
    let mut cpu = chinese_ime_lm::Reranker::new(std::sync::Arc::new(
        chinese_ime_lm::SentenceModel::load(&std::fs::read(&source).unwrap()).unwrap(),
    ));
    let long = ["甲", "乙", "丙", "丁", "人", "我"].map(|s| s.repeat(63));
    let texts = long.each_ref().map(String::as_str);
    let full = "今天".repeat(40);
    let mut checks = 0;
    assert!(
        ranker
            .log_probabilities(&full, &texts, || {
                checks += 1;
                checks < 3
            })
            .unwrap()
            .is_none()
    );
    let cases: [(&str, &[&str]); 5] = [
        ("我去", &["现", "西安"]),
        ("请检查", &["编译错误", "边译错误", "编译", "变异"]),
        (&full, &texts),
        (&full, &["编译错误", "边译错误", "编译", "变异"]),
        ("请检查", &["编译错误", "编译", "边译错误"]),
    ];
    for (context, candidates) in cases {
        let actual = ranker
            .log_probabilities(context, candidates, || true)
            .unwrap()
            .unwrap();
        let expected = cpu.log_probabilities(context, candidates, || true).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() < if device == "gpu" { 0.0001 } else { 0.03 },
                "{device}: {actual} != {expected}"
            );
        }
    }
}
