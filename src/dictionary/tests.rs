use super::*;
use crate::{CandidateSource, Decoder, Session};
use std::{io::Cursor, sync::Arc};

fn read_table(reader: impl BufRead, user: bool) -> Result<Dictionary, DictionaryError> {
    let mut dictionary = Dictionary::empty();
    super::read(
        reader,
        if user { Table::User } else { Table::Main },
        &mut dictionary,
    )?;
    Ok(dictionary)
}
fn read_path(path: &Path, user: bool) -> Result<Dictionary, DictionaryError> {
    let mut dictionary = Dictionary::empty();
    super::read_file(
        path,
        if user { Table::User } else { Table::Main },
        &mut dictionary,
    )?;
    Ok(dictionary)
}

#[test]
fn english_words_are_dropped_from_public_tables_and_rejected_from_user_tables() {
    let chinese = "...\n你\tni\t10\n公婆\tgong po\t30\nB站\tbi zhan\t40\n";
    let public = Dictionary::from_rime_reader(Cursor::new(format!(
        "{chinese}GPU\tgpu\t100\nRust\trust\t100\n"
    )))
    .unwrap();
    assert_eq!(public.len(), 3);
    for row in ["Rust\trust", "GPU\tgpu", "abc\ta b c"] {
        let error = read_table(Cursor::new(format!("...\n{row}\n")), true).unwrap_err();
        assert!(
            matches!(error, DictionaryError::InvalidRow { line: 2, ref detail }
                    if detail.contains("English words are unsupported")),
            "{error}"
        );
    }
    let digits = read_table(Cursor::new("...\n123\tyi er san\n"), true).unwrap();
    assert_eq!(digits.entry(0).text, "123");
}

#[test]
fn table_validation_keeps_user_limits_and_original_io_causes() {
    for user in [false, true] {
        for row in [
            "你\tNI",
            "你\tni\tNaN",
            "你\tni\t-1",
            "你\tni\t1\textra",
            "你\0\tni",
        ] {
            assert!(
                matches!(
                    read_table(Cursor::new(format!("...\n{row}\n")), user),
                    Err(DictionaryError::InvalidRow { line: 2, .. })
                ),
                "{row:?}, user={user}"
            );
        }
        assert!(read_table(Cursor::new("no header\n你\tni\n"), user).is_err());
    }
    assert!(read_table(Cursor::new("...\n"), true).unwrap().is_empty());
    assert!(matches!(
        Dictionary::from_rime_reader(Cursor::new("...\n")),
        Err(DictionaryError::Empty)
    ));
    let max_key = format!("...\n词\t{}\n", "a".repeat(USER_MAX_KEY_BYTES));
    assert_eq!(read_table(Cursor::new(&max_key), true).unwrap().len(), 1);
    let too_long = format!("...\n词\t{}\n", "a".repeat(USER_MAX_KEY_BYTES + 1));
    assert!(read_table(Cursor::new(too_long), true).is_err());
    let max_rows = format!("...\n{}", "词\tni\n".repeat(USER_MAX_ENTRIES));
    assert_eq!(
        read_table(Cursor::new(&max_rows), true).unwrap().len(),
        USER_MAX_ENTRIES
    );
    assert!(read_table(Cursor::new(max_rows + "词\tni\n"), true).is_err());

    let error = read_table(Cursor::new(b"...\n\xff"), false).unwrap_err();
    let cause = std::error::Error::source(&error).unwrap();
    assert_eq!(
        cause.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn pooled_rows_preserve_unicode_syllabifications_and_weight_bits() {
    let dictionary = Dictionary::from_rime_reader(Cursor::new(
        "...\r\n西安\txi an\t1.125\r\n西安\txi an\t2.25\r\n西安\txian\t2.25\r\n先\txian\t-0.0\r\n",
    ))
    .unwrap();
    assert_eq!(dictionary.len(), 3);
    let mut rows: Vec<_> = dictionary
        .exact("xian")
        .map(|entry| (entry.text, entry.ends.to_vec(), entry.weight.to_bits()))
        .collect();
    rows.sort();
    let mut expected = vec![
        ("西安", vec![2, 4], 2.25f32.to_bits()),
        ("西安", vec![4], 2.25f32.to_bits()),
        ("先", vec![4], (-0.0f32).to_bits()),
    ];
    expected.sort();
    assert_eq!(rows, expected);
    for row in ["GPU\tGPU", "Rust\trust\tNaN"] {
        assert!(matches!(
            Dictionary::from_rime_reader(Cursor::new(format!("...\n{row}\n"))),
            Err(DictionaryError::InvalidRow { line: 2, .. })
        ));
    }
}

#[test]
fn short_and_final_prefixes_keep_exact_priority_and_partial_matches_separate() {
    let dictionary = Dictionary::from_rime_reader(Cursor::new(
        "...\n甲\ta\n乙\taa\n丙\taaaa\n丁\tzzza\n甲\tzzz\t1\n乙\tzzz\t2\n甲\tzzz\t2\n丙\tzzz\t3\n",
    ))
    .unwrap();
    let query = |key: &str| {
        let (rows, prefix) = dictionary.exact_prefix(key);
        (rows.map(|e| e.text).collect::<Vec<_>>(), prefix)
    };
    assert_eq!(query("a"), (vec!["甲"], true));
    assert_eq!(query("aa"), (vec!["乙"], true));
    assert_eq!(query("aaa"), (vec![], true));
    assert_eq!(query("aaaaa"), (vec![], false));
    assert_eq!(query("zz"), (vec![], true));
    assert_eq!(query("zzz"), (vec!["丙", "乙", "甲"], true));
    assert_eq!(query("zzza"), (vec!["丁"], true));
    assert_eq!(query("zzzz"), (vec![], false));
}

#[test]
fn prefix_indexes_preserve_syllable_boundaries_and_full_initials() {
    let dictionary = Dictionary::from_rime_reader(Cursor::new(
            "...\n甲\ta b c de\t2\n乙\ta b c def\t3\n丙\ta b c d ef\t4\n丁\ta b c d fg\t5\n戊\ta b c de fg\t6\n",
        )).unwrap();
    let completed = |key: &str| {
        dictionary
            .completions(key)
            .map(|e| e.text)
            .collect::<Vec<_>>()
    };
    assert_eq!(completed("abcd"), ["乙", "甲"]);
    assert_eq!(completed("abcde"), ["丙", "乙"]);
    assert_eq!(completed("abcdef"), ["戊"]);
    let abbreviated = |key: &[u8]| {
        dictionary
            .by_initials(key)
            .map(|e| e.text)
            .collect::<Vec<_>>()
    };
    assert_eq!(abbreviated(b"abcd"), ["乙", "甲"]);
    assert_eq!(abbreviated(b"abcde"), ["丙"]);
    assert_eq!(abbreviated(b"abcdf"), ["戊", "丁"]);
}

#[test]
fn pool_offsets_and_pinyin_length_reject_overflow() {
    assert_eq!(string_end(u32::MAX as usize - 1, 1), Ok(u32::MAX));
    assert!(string_end(u32::MAX as usize, 1).is_err());
    assert!(string_end(usize::MAX, 1).is_err());
    let longest = "a".repeat(usize::from(u16::MAX));
    let dictionary = read_table(Cursor::new(format!("...\n词\t{longest}\n")), false).unwrap();
    assert_eq!(dictionary.entry(0).ends, &[u16::MAX]);
    let error = read_table(Cursor::new(format!("...\n词\t{longest}a\n")), false).unwrap_err();
    assert!(
        matches!(error, DictionaryError::InvalidRow { line: 2, ref detail }
            if detail == "pinyin exceeds 65535 bytes")
    );
}

#[test]
fn user_dictionary_merge_preserves_partial_selection_and_completion() {
    let directory =
        std::env::temp_dir().join(format!("yanliu-user-dictionary-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    for name in [
        "8105.dict.yaml",
        "base.dict.yaml",
        "ext.dict.yaml",
        "41448.dict.yaml",
    ] {
        std::fs::write(directory.join(name), "...\n你\tni\t1\n").unwrap();
    }
    let user = directory.join("user.dict.yaml");
    std::fs::write(&user, "...\n砚流\tyan liu\t10\n砚流\tyan liu\t20\n").unwrap();
    let dictionary = Dictionary::load_dir(&directory, Some(&user)).unwrap();
    assert_eq!(dictionary.len(), 2);
    assert_eq!(dictionary.exact("yanliu").next().unwrap().weight, 20.0);
    let decoder = Arc::new(Decoder::new(dictionary));
    let mut session = Session::new(Arc::clone(&decoder), None);
    session.insert("yan'liu'ni").unwrap();
    let index = session
        .candidates()
        .iter()
        .position(|c| c.text == "砚流")
        .unwrap();
    let candidate = &session.candidates()[index];
    assert_eq!(candidate.consumed, 8);
    assert_eq!(candidate.source, CandidateSource::ExactDictionary);
    assert_eq!(session.select(index).as_deref(), Some("砚流"));
    assert_eq!(session.input(), "ni");
    let mut session = Session::new(decoder, None);
    session.insert("yanli").unwrap();
    let candidate = session
        .candidates()
        .iter()
        .find(|c| c.text == "砚流")
        .unwrap();
    assert_eq!(candidate.consumed, 5);
    assert_eq!(candidate.source, CandidateSource::Completion);
    assert!(
        !session.candidates().iter().any(|c| c.text == "砚流"
            && c.consumed == 5
            && c.source != CandidateSource::Completion)
    );
    // Public tables name the failing file too.
    let base = directory.join("base.dict.yaml");
    std::fs::write(&base, "...\n你\tNI\n").unwrap();
    let error = Dictionary::load_dir(&directory, None)
        .unwrap_err()
        .to_string();
    assert!(
        error.starts_with(&base.display().to_string()) && error.contains("line 2"),
        "{error}"
    );
    std::fs::write(&user, vec![b'#'; USER_MAX_BYTES as usize + 1]).unwrap();
    assert!(
        read_path(&user, true)
            .unwrap_err()
            .to_string()
            .contains("exceeds 8 MiB")
    );
    let error = read_path(&directory.join("missing.dict.yaml"), true).unwrap_err();
    let cause = std::error::Error::source(&error).unwrap();
    let cause = cause.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(cause.kind(), io::ErrorKind::NotFound);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn missing_letter_prefixes_match_exhaustive_exact_buckets() {
    let d = Dictionary::from_rime_reader(Cursor::new(
            "...\n甲\ta\t1\n乙\ta b\t2\n丙\ta b c\t3\n丁\tb a c\t4\n戊\tc a b\t5\n己\ta b\t6\n庚\tx b c d\t7\n辛\ta x b c\t8\n",
        ))
        .unwrap();
    for key in ["a", "ab", "bc", "xbc", "abc", "zz", "bcd"] {
        let mut actual = Vec::new();
        d.visit_missing_letter_prefixes(key, |end, p, to, rows| {
            for row in rows {
                actual.push((end, p, to, row.text.to_string()));
            }
        });
        let mut expected = Vec::new();
        for end in 1..=key.len() {
            for p in 0..=end {
                for to in b'a'..=b'z' {
                    let mut changed = key[..end].to_owned();
                    changed.insert(p, char::from(to));
                    for row in d.exact(&changed) {
                        expected.push((end, p, to, row.text.to_string()));
                    }
                }
            }
        }
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected, "{key}");
    }
}
