use super::*;
use crate::Dictionary;
use std::{
    io::Cursor,
    path::{Path, PathBuf},
    pin::Pin,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use zbus::{
    Message, Proxy, export::futures_core::Stream, object_server::InterfaceRef, proxy::SignalStream,
    zvariant::Array,
};

const FIXTURE: &str = "...\n你\tni\t100\n泥\tni\t90\n拟\tni\t80\n好\thao\t100\n你好\tni hao\t100\n";
const WAIT: Duration = Duration::from_secs(5);

fn decoder(fixture: &str) -> Arc<Decoder> {
    Arc::new(Decoder::new(
        Dictionary::from_rime_reader(Cursor::new(fixture)).unwrap(),
    ))
}
/// `count` homophones of `ni`, the first one weighted highest.
fn homophones(count: u32) -> Arc<Decoder> {
    let mut fixture = String::from("...\n");
    for i in 0..count {
        let text = char::from_u32(0x4e00 + i).unwrap();
        fixture.push_str(&format!("{text}\tni\t{}\n", 1000 - i));
    }
    decoder(&fixture)
}
fn take_job(queue: &RankQueue) -> RankJob {
    queue.pending.lock().unwrap().pop_front().unwrap()
}

struct TestBus {
    daemon: Child,
    directory: PathBuf,
    connection: Connection,
    client: Connection,
}
impl TestBus {
    async fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "yanliu-ibus-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let address = format!("unix:path={}/bus", directory.display());
        let daemon = Command::new("ibus-daemon")
            .args([
                "--single",
                "--panel=disable",
                "--config=disable",
                "--emoji-extension=disable",
                "--cache=none",
                &format!("--address={address}"),
            ])
            .env("IBUS_ADDRESS", &address)
            .env("XDG_STATE_HOME", directory.join("state"))
            .env("XDG_CONFIG_HOME", directory.join("config"))
            .env("XDG_CACHE_HOME", directory.join("cache"))
            .env("XDG_DATA_HOME", directory.join("data"))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("test requires ibus-daemon");
        let start = Instant::now();
        while !directory.join("bus").exists() {
            assert!(start.elapsed() < WAIT);
            std::thread::sleep(Duration::from_millis(2));
        }
        let connection = zbus::connection::Builder::address(address.as_str())
            .unwrap()
            // Serving at build time starts the object server before any call arrives.
            .serve_at("/test", Service)
            .unwrap()
            .build()
            .await
            .unwrap();
        let client = zbus::connection::Builder::address(address.as_str())
            .unwrap()
            .build()
            .await
            .unwrap();
        Self {
            daemon,
            directory,
            connection,
            client,
        }
    }
    /// Serve an engine at /test/engine/{id}, as CreateEngine would.
    async fn engine(
        &self,
        queue: &Arc<RankQueue>,
        id: u64,
        session: Session,
    ) -> (Proxy<'static>, InterfaceRef<Engine>) {
        let path = format!("/test/engine/{id}");
        let server = self.connection.object_server();
        server
            .at(path.as_str(), Engine::new(session, queue.clone()))
            .await
            .unwrap();
        server.at(path.as_str(), Service).await.unwrap();
        server
            .remove::<zbus::fdo::Properties, _>(path.as_str())
            .await
            .unwrap();
        server.at(path.as_str(), EngineProperties).await.unwrap();
        let proxy = Proxy::new_owned(
            self.client.clone(),
            self.connection.unique_name().unwrap().to_owned(),
            path.clone(),
            "org.freedesktop.IBus.Engine",
        )
        .await
        .unwrap();
        (proxy, server.interface(path.as_str()).await.unwrap())
    }
}
impl Drop for TestBus {
    fn drop(&mut self) {
        self.daemon.kill().unwrap();
        self.daemon.wait().unwrap();
        std::fs::remove_dir_all(&self.directory).unwrap();
    }
}

async fn key(proxy: &Proxy<'_>, keyval: u32) -> bool {
    key_with(proxy, keyval, 0).await
}
async fn key_with(proxy: &Proxy<'_>, keyval: u32, state: u32) -> bool {
    tokio::time::timeout(WAIT, proxy.call("ProcessKeyEvent", &(keyval, 0_u32, state)))
        .await
        .expect("ProcessKeyEvent did not return in time")
        .unwrap()
}
async fn type_text(proxy: &Proxy<'_>, text: &str) {
    for byte in text.bytes() {
        assert!(key(proxy, byte.into()).await, "{text}");
    }
}
async fn surrounding(
    proxy: &Proxy<'_>,
    text: Value<'_>,
    cursor: u32,
    anchor: u32,
) -> zbus::Result<()> {
    proxy
        .call("SetSurroundingText", &(text, cursor, anchor))
        .await
}
async fn next_signal(signals: &mut SignalStream<'_>) -> Message {
    tokio::time::timeout(
        WAIT,
        std::future::poll_fn(|cx| Pin::new(&mut *signals).poll_next(cx)),
    )
    .await
    .expect("expected D-Bus signal did not arrive in time")
    .unwrap()
}
fn member(message: &Message) -> String {
    message.header().member().unwrap().to_string()
}
/// The string inside a serialized IBusText.
fn text(value: &Value<'_>) -> String {
    let text: &Structure = value.downcast_ref().unwrap();
    <&str>::try_from(&text.fields()[2]).unwrap().to_owned()
}
/// Visibility of the next lookup table.
async fn wait_lookup(signals: &mut SignalStream<'_>) -> bool {
    loop {
        let message = next_signal(signals).await;
        if member(&message) == "UpdateLookupTable" {
            let (_, visible): (OwnedValue, bool) = message.body().deserialize().unwrap();
            return visible;
        }
    }
}
/// Emit a marker preedit and return every signal that preceded it.
async fn barrier(signals: &mut SignalStream<'_>, emitter: &SignalEmitter<'_>) -> Vec<Message> {
    Engine::update_preedit_text(emitter, text_value("barrier"), 0, false, 0)
        .await
        .unwrap();
    let mut before = Vec::new();
    loop {
        let message = next_signal(signals).await;
        if member(&message) == "UpdatePreeditText" {
            let (value, ..): (OwnedValue, u32, bool, u32) = message.body().deserialize().unwrap();
            if text(&value) == "barrier" {
                return before;
            }
        }
        before.push(message);
    }
}
/// Panel text and visibility of the next publication, which must clear the
/// inline preedit and commit nothing.
async fn auxiliary(signals: &mut SignalStream<'_>) -> (String, bool) {
    let mut auxiliary = None;
    let mut preedit_cleared = false;
    loop {
        let message = next_signal(signals).await;
        match member(&message).as_str() {
            "UpdatePreeditText" => {
                let (value, cursor, visible, mode): (OwnedValue, u32, bool, u32) =
                    message.body().deserialize().unwrap();
                assert_eq!(
                    (text(&value).as_str(), cursor, visible, mode),
                    ("", 0, false, PREEDIT_MODE_CLEAR)
                );
                preedit_cleared = true;
            }
            "UpdateAuxiliaryText" => {
                let (value, visible): (OwnedValue, bool) = message.body().deserialize().unwrap();
                auxiliary = Some((text(&value), visible));
            }
            "UpdateLookupTable" => {
                assert!(preedit_cleared, "publish omitted the empty preedit");
                return auxiliary.expect("publish omitted auxiliary text");
            }
            other => panic!("unexpected {other} in a panel update"),
        }
    }
}
/// Text committed before the next lookup table.
async fn committed(signals: &mut SignalStream<'_>) -> String {
    let mut committed = String::new();
    loop {
        let message = next_signal(signals).await;
        match member(&message).as_str() {
            "CommitText" => {
                let (value,): (OwnedValue,) = message.body().deserialize().unwrap();
                committed.push_str(&text(&value));
            }
            "UpdateLookupTable" => return committed,
            _ => {}
        }
    }
}

#[tokio::test]
async fn uppercase_pinyin_stays_raw_and_selection_commits_chinese() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let learning = Arc::new(Learning::new(false));
    let session = Session::new(
        decoder("...\n用\tyong\t100\n开发\tkai fa\t100\n"),
        Some(learning.clone()),
    );
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    type_text(&proxy, "YongKaiFa").await;
    let index = {
        let engine = engine.get().await;
        assert_eq!(engine.session.input(), "YongKaiFa");
        engine
            .session
            .candidates()
            .iter()
            .position(|c| c.text == "用开发" && c.consumed == 9)
            .unwrap()
    };
    for _ in 0..index {
        assert!(key(&proxy, KEYSYM_DOWN).await);
    }
    barrier(&mut signals, engine.signal_emitter()).await;
    assert_eq!(learning.revision(), 0);
    assert!(key(&proxy, KEYSYM_SPACE).await);
    assert_eq!(committed(&mut signals).await, "用开发");
    assert!(engine.get().await.session.input().is_empty());
    assert_eq!(learning.revision(), 1);
}

#[tokio::test]
async fn digits_space_and_punctuation_select_or_flush_before_the_reply() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    // Twelve exact homophones and their partial completions: the last
    // page holds fewer than four candidates.
    let homophones = homophones(12);
    for (id, (input, last_page, keyval, selects, expected)) in [
        ("ni", false, b'1', true, "一"),
        ("ni", false, b' ', true, "一"),
        ("ni", false, b',', true, "一，"),
        ("ni", false, b'0', false, "ni"),
        ("ni", true, b'4', false, "ni"),
        ("ni", true, b'9', false, "ni"),
        ("zzz", false, b' ', false, "zzz"),
        ("zzz", false, b'1', false, "zzz"),
    ]
    .into_iter()
    .enumerate()
    {
        let learning = Arc::new(Learning::new(false));
        let session = Session::new(homophones.clone(), Some(learning.clone()));
        let (proxy, engine) = bus.engine(&queue, id as u64, session).await;
        let mut signals = proxy.receive_all_signals().await.unwrap();
        type_text(&proxy, input).await;
        if last_page {
            assert!(key(&proxy, KEYSYM_PAGE_DOWN).await);
            assert!(key(&proxy, KEYSYM_PAGE_DOWN).await);
            let engine = engine.get().await;
            let len = engine.session.candidates().len();
            assert!(engine.page_start() + PAGE_SIZE >= len && len - engine.page_start() < 4);
        }
        barrier(&mut signals, engine.signal_emitter()).await;
        let reply = proxy
            .call_method("ProcessKeyEvent", &(u32::from(keyval), 0_u32, 0_u32))
            .await
            .unwrap();
        assert_eq!(reply.body().deserialize::<bool>().unwrap(), selects);
        // An unhandled key reaches the application after this reply, so
        // every commit and panel update must precede it on the wire.
        let mut commits = String::new();
        loop {
            let message = next_signal(&mut signals).await;
            assert!(message.primary_header().serial_num() < reply.primary_header().serial_num());
            match member(&message).as_str() {
                "CommitText" => {
                    let (value,): (OwnedValue,) = message.body().deserialize().unwrap();
                    commits.push_str(&text(&value));
                }
                "UpdateLookupTable" => {
                    let (_, visible): (OwnedValue, bool) = message.body().deserialize().unwrap();
                    assert!(!visible);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(commits, expected, "{input} {}", char::from(keyval));
        assert_eq!(engine.get().await.session.context(), expected);
        assert!(engine.get().await.session.input().is_empty());
        assert_eq!(learning.revision(), u64::from(selects));
    }
}

#[tokio::test]
async fn panel_notes_the_highlighted_candidate_kind_and_click_commits_it() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    type Kind = fn(&CandidateSource) -> bool;
    let ordinary: Kind = |source| {
        matches!(
            source,
            CandidateSource::ExactDictionary | CandidateSource::Composed
        )
    };
    let completion: Kind = |source| *source == CandidateSource::Completion;
    let transposition: Kind = |source| matches!(source, CandidateSource::Transposition { .. });
    let neighbor: Kind = |source| matches!(source, CandidateSource::NeighborSubstitution { .. });
    let missing: Kind = |source| matches!(source, CandidateSource::MissingLetter { .. });
    let partial = "；部分转换：保留剩余拼音";
    for (id, (input, target, kind, note)) in [
        ("ni", "你", ordinary, String::new()),
        ("nih", "你好", completion, "；补全：包含未输入内容".into()),
        ("niha", "你好", completion, "；补全：包含未输入内容".into()),
        ("nix", "你", ordinary, partial.into()),
        ("in", "你", transposition, "；纠错：相邻字母换位".into()),
        (
            "inx",
            "你",
            transposition,
            format!("{partial}；纠错：相邻字母换位"),
        ),
        ("no", "你", neighbor, "；纠错：同排邻键替换".into()),
        (
            "nox",
            "你",
            neighbor,
            format!("{partial}；纠错：同排邻键替换"),
        ),
        ("ihao", "你好", missing, "；纠错：补回漏键".into()),
        (
            "ihaoq",
            "你好",
            missing,
            format!("{partial}；纠错：补回漏键"),
        ),
        ("niha'", "你好", missing, "；纠错：补回漏键".into()),
    ]
    .into_iter()
    .enumerate()
    {
        let (proxy, engine) = bus
            .engine(&queue, id as u64, Session::new(decoder(FIXTURE), None))
            .await;
        let mut signals = proxy.receive_all_signals().await.unwrap();
        type_text(&proxy, input).await;
        let index = engine
            .get()
            .await
            .session
            .candidates()
            .iter()
            .position(|c| c.text == target && kind(&c.source))
            .expect("fixture recalls the target candidate");
        assert!(index < PAGE_SIZE);
        barrier(&mut signals, engine.signal_emitter()).await;
        assert!(key(&proxy, KEYSYM_UP).await);
        let mut shown = auxiliary(&mut signals).await;
        for _ in 0..index {
            assert!(key(&proxy, KEYSYM_DOWN).await);
            shown = auxiliary(&mut signals).await;
        }
        assert_eq!(shown, (format!("{input}▏{note}"), true));
        proxy
            .call::<_, _, ()>(
                "CandidateClicked",
                &(index as u32, MOUSE_BUTTON_LEFT, 0_u32),
            )
            .await
            .unwrap();
        assert_eq!(committed(&mut signals).await, target, "{input}");
    }
}

#[tokio::test]
async fn scored_tail_without_a_promotion_publishes_and_digit_selection_uses_it() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let session = Session::new(decoder("...\n你\tni\t100\n泥\tni\t90\n拟\tni\t80\n"), None);
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    type_text(&proxy, "ni").await;
    barrier(&mut signals, engine.signal_emitter()).await;
    let before = engine.get().await.session.candidates().to_vec();
    assert_eq!(
        before[..3]
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>(),
        ["你", "泥", "拟"]
    );
    let unchanged = take_job(&queue);
    let changed = RankJob {
        path: unchanged.path.clone(),
        generation: unchanged.generation.clone(),
        serial: unchanged.serial,
        snapshot: engine.get().await.session.snapshot(),
    };
    unchanged
        .publish(&bus.connection, &Promotion::for_test(None, &[1, 0, 2]))
        .await
        .unwrap();
    assert!(
        barrier(&mut signals, engine.signal_emitter())
            .await
            .is_empty()
    );
    changed
        .publish(&bus.connection, &Promotion::for_test(None, &[0, 2, 1]))
        .await
        .unwrap();
    let updates = barrier(&mut signals, engine.signal_emitter()).await;
    assert!(
        updates
            .iter()
            .any(|message| member(message) == "UpdateLookupTable")
    );
    let mut expected = before;
    expected.swap(1, 2);
    assert_eq!(engine.get().await.session.candidates(), expected);
    assert!(key(&proxy, b'2'.into()).await);
    assert_eq!(committed(&mut signals).await, "拟");
}

#[tokio::test]
async fn unchanged_ranking_keeps_feedback_without_republishing_the_menu() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let learning = Arc::new(Learning::new(true));
    let mut session = Session::new(
        decoder("...\n你\tni\t100\n泥\tni\t90\n拟\tni\t80\n"),
        Some(learning.clone()),
    );
    session.set_context("道路上的");
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    type_text(&proxy, "ni").await;
    barrier(&mut signals, engine.signal_emitter()).await;
    let candidates = engine.get().await.session.candidates().to_vec();
    let mut promotion = Promotion::for_test(Some(0), &[0, 1, 2]);
    promotion.feedback = true;
    promotion.scores = [-1.0, -1.2, -20.0]
        .into_iter()
        .enumerate()
        .map(|(index, language)| crate::model::CandidateScore {
            index,
            language,
            dictionary: 0.0,
            recency: 0.0,
            personal: 0.0,
            count: 0,
            frequency: 0.0,
            total: 0.0,
        })
        .collect();
    take_job(&queue)
        .publish(&bus.connection, &promotion)
        .await
        .unwrap();
    assert!(
        barrier(&mut signals, engine.signal_emitter())
            .await
            .is_empty()
    );
    assert!(key(&proxy, b'2'.into()).await);
    assert_eq!(committed(&mut signals).await, "泥");
    let mut counts = vec![0; candidates.len()];
    counts[1] = 1;
    assert_eq!(learning.counts("ni", &candidates), counts);
    assert_eq!(
        learning.personal_scores("ni", "道路上的", &candidates),
        vec![0.0; candidates.len()]
    );
}

#[tokio::test]
async fn panel_shows_raw_input_and_only_the_current_ranking_reorders() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let session = Session::new(decoder("...\n你\tni\t100\n泥\tni\t90\n拟\tni\t80\n"), None);
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    assert!(key(&proxy, b'n'.into()).await);
    let stale = take_job(&queue);
    assert_eq!(stale.snapshot.input, "n");
    assert!(auxiliary(&mut signals).await.0.starts_with("n▏"));
    assert!(key(&proxy, b'i'.into()).await);
    assert_eq!(auxiliary(&mut signals).await, ("ni▏".into(), true));
    let mut expected = engine.get().await.session.candidates().to_vec();
    let last = expected.last().unwrap();
    assert_eq!(
        (&last.source, last.consumed),
        (&CandidateSource::Completion, 1)
    );
    // The stale "n" job publishes nothing; the "ni" job promotes a full
    // conversion and leaves the partial completion in place.
    stale
        .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
        .await
        .unwrap();
    let current = take_job(&queue);
    assert_eq!(current.snapshot.input, "ni");
    current
        .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
        .await
        .unwrap();
    assert_eq!(auxiliary(&mut signals).await, ("ni▏".into(), true));
    expected[..=1].rotate_right(1);
    assert_eq!(engine.get().await.session.candidates(), expected);
    for (keyval, shown) in [
        (KEYSYM_LEFT, "n▏i"),
        (KEYSYM_LEFT, "▏ni"),
        (KEYSYM_LEFT, "▏ni"),
        (KEYSYM_RIGHT, "n▏i"),
        (KEYSYM_END, "ni▏"),
        (KEYSYM_HOME, "▏ni"),
    ] {
        assert!(key(&proxy, keyval).await);
        assert_eq!(auxiliary(&mut signals).await, (shown.into(), true));
    }
    assert_eq!(engine.get().await.session.input(), "ni");
    assert!(key(&proxy, KEYSYM_ESCAPE).await);
    assert_eq!(auxiliary(&mut signals).await, (String::new(), false));
    assert!(!key(&proxy, KEYSYM_HOME).await);
    // Raw input stays visible when nothing can be recalled.
    for shown in ["z▏", "zz▏"] {
        assert!(key(&proxy, b'z'.into()).await);
        assert_eq!(auxiliary(&mut signals).await, (shown.into(), true));
    }
    assert!(engine.get().await.session.candidates().is_empty());
}

#[tokio::test]
async fn shortcuts_and_modifier_presses_pass_through_untouched() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let learning = Arc::new(Learning::new(false));
    let session = Session::new(decoder(FIXTURE), Some(learning.clone()));
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    let observe = |engine: &Engine| {
        (
            engine.session.input().to_owned(),
            engine.session.candidates().to_vec(),
            engine.session.revision(),
            engine.generation.load(Ordering::Acquire),
            engine.cursor,
        )
    };
    // Shift, Control, Alt and Super presses.
    let presses = [0xffe1, 0xffe3, 0xffe9, 0xffeb].map(|keyval| (keyval, 0));
    let states = [
        MODIFIER_RELEASE,
        MODIFIER_CONTROL,
        MODIFIER_CONTROL | 1,
        MODIFIER_CONTROL | MODIFIER_MOD1,
        MODIFIER_MOD1,
        MODIFIER_MOD4,
        MODIFIER_SUPER,
        MODIFIER_HYPER,
        MODIFIER_META,
    ];
    let keys = b"epcEx/,!019"
        .iter()
        .map(|&byte| u32::from(byte))
        .chain([KEYSYM_HOME, KEYSYM_END]);
    let shortcuts = states
        .into_iter()
        .flat_map(|state| keys.clone().map(move |keyval| (keyval, state)));
    let attempts: Vec<_> = presses.into_iter().chain(shortcuts).collect();
    for active in [false, true] {
        if active {
            type_text(&proxy, "ni").await;
            assert!(key(&proxy, KEYSYM_DOWN).await);
        }
        barrier(&mut signals, engine.signal_emitter()).await;
        let before = observe(&*engine.get().await);
        for &(keyval, state) in &attempts {
            assert!(
                !key_with(&proxy, keyval, state).await,
                "active={active}, key={keyval:#x}, state={state:#x}"
            );
            assert_eq!(observe(&*engine.get().await), before);
        }
        assert_eq!(learning.revision(), 0);
        let emitted = barrier(&mut signals, engine.signal_emitter()).await;
        assert!(emitted.is_empty(), "shortcuts emitted signals");
    }
}

#[tokio::test]
async fn pending_ranking_does_not_block_keys_and_navigation_keeps_the_order() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let (proxy, engine) = bus
        .engine(&queue, 1, Session::new(decoder(FIXTURE), None))
        .await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    // The key returns and publishes before its ranking is processed.
    assert!(key(&proxy, b'n'.into()).await);
    let pending = take_job(&queue);
    assert!(wait_lookup(&mut signals).await);
    let shown = engine.get().await.session.candidates().to_vec();
    assert!(key(&proxy, KEYSYM_DOWN).await);
    assert!(wait_lookup(&mut signals).await);
    pending
        .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
        .await
        .unwrap();
    {
        let engine = engine.get().await;
        assert_eq!(engine.cursor, 1);
        assert_eq!(engine.session.candidates(), shown);
    }
    let late = barrier(&mut signals, engine.signal_emitter()).await;
    assert!(late.is_empty(), "late ranking reordered navigation");
}

#[tokio::test]
async fn later_pages_select_by_digit_or_click_after_cancelling_late_ranking() {
    let bus = TestBus::new().await;
    let homophones = homophones(40);
    let lowest = char::from_u32(0x4e00 + 39).unwrap().to_string();
    for (id, (click, last)) in [(false, false), (true, false), (false, true), (true, true)]
        .into_iter()
        .enumerate()
    {
        let queue = Arc::default();
        let learning = Arc::new(Learning::new(false));
        let id = 10 * (id as u64 + 1);
        let session = Session::new(homophones.clone(), Some(learning.clone()));
        let (proxy, engine) = bus.engine(&queue, id, session).await;
        let mut signals = proxy.receive_all_signals().await.unwrap();
        assert!(key(&proxy, b'n'.into()).await);
        let first = take_job(&queue);
        assert!(wait_lookup(&mut signals).await);
        assert!(key(&proxy, b'i'.into()).await);
        assert!(wait_lookup(&mut signals).await);
        let shown = engine.get().await.session.candidates().to_vec();
        // Every exact homophone stays reachable beyond the ordinary budget.
        for i in 0..40 {
            let text = char::from_u32(0x4e00 + i).unwrap().to_string();
            assert!(shown.iter().any(|c| c.text == text
                && c.consumed == 2
                && c.source == CandidateSource::ExactDictionary));
        }
        let selected = if last {
            shown.len() - 1
        } else {
            shown.iter().position(|c| c.text == lowest).unwrap()
        };
        let final_page = selected / PAGE_SIZE;
        for page in 1..=final_page {
            proxy.call::<_, _, ()>("PageDown", &()).await.unwrap();
            let message = loop {
                let message = next_signal(&mut signals).await;
                if member(&message) == "UpdateLookupTable" {
                    break message;
                }
            };
            let (table, visible): (OwnedValue, bool) = message.body().deserialize().unwrap();
            assert!(visible);
            let table = Structure::try_from(table).unwrap();
            let fields = table.fields();
            assert_eq!(u32::try_from(&fields[2]).unwrap(), PAGE_SIZE as u32);
            assert_eq!(
                u32::try_from(&fields[3]).unwrap(),
                (page * PAGE_SIZE) as u32
            );
            let rows: Vec<_> = <&Array>::try_from(&fields[7])
                .unwrap()
                .inner()
                .iter()
                .map(text)
                .collect();
            assert!(rows.iter().eq(shown.iter().map(|c| &c.text)));
        }
        // The in-flight "n" job and the queued "ni" job are both stale.
        first
            .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
            .await
            .unwrap();
        take_job(&queue)
            .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
            .await
            .unwrap();
        {
            let engine = engine.get().await;
            assert_eq!(engine.cursor, final_page * PAGE_SIZE);
            assert_eq!(engine.session.candidates(), shown);
        }
        let late = barrier(&mut signals, engine.signal_emitter()).await;
        assert!(late.is_empty(), "late ranking reordered navigation");
        let slot = (selected % PAGE_SIZE) as u32;
        if click {
            proxy
                .call::<_, _, ()>("CandidateClicked", &(slot, MOUSE_BUTTON_LEFT, 0_u32))
                .await
                .unwrap();
        } else {
            assert!(key(&proxy, u32::from(b'1') + slot).await);
        }
        let candidate = &shown[selected];
        assert_eq!(committed(&mut signals).await, candidate.text);
        assert_eq!(
            engine.get().await.session.input(),
            &"ni"[candidate.consumed..]
        );
        if candidate.source == CandidateSource::Completion {
            assert_eq!(learning.revision(), 0);
        } else {
            let raw = &"ni"[..candidate.consumed];
            assert_eq!(learning.counts(raw, std::slice::from_ref(candidate)), [1]);
        }
    }
}

#[tokio::test]
async fn surrounding_text_sets_context_before_the_selection_and_rejects_bad_input() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let (proxy, engine) = bus
        .engine(&queue, 1, Session::new(decoder(FIXTURE), None))
        .await;
    // IBus offsets count Unicode scalar values, including combining marks.
    let text = "前中😀e\u{301}选😺a\u{301}后";
    let long = format!("{}中😀e\u{301}选后", "前".repeat(66));
    let long_context = format!("{}中😀e\u{301}", "前".repeat(60));
    for (text, cursor, anchor, context) in [
        (text, 9, 5, "前中😀e\u{301}"),
        (text, 5, 9, "前中😀e\u{301}"),
        (text, 9, 9, "前中😀e\u{301}选😺a\u{301}"),
        (text, 4, 4, "前中😀e"),
        (text, 9, 0, ""),
        (text, 0, 9, ""),
        (text, 0, 0, ""),
        (text, 10, 10, text),
        ("", 0, 0, ""),
        (long.as_str(), 71, 70, long_context.as_str()),
        (long.as_str(), 70, 71, long_context.as_str()),
    ] {
        surrounding(&proxy, text_value(text), cursor, anchor)
            .await
            .unwrap();
        assert_eq!(
            engine.get().await.session.context(),
            context,
            "cursor={cursor}, anchor={anchor}"
        );
    }
    surrounding(&proxy, text_value("原上下文"), 4, 4)
        .await
        .unwrap();
    let short = "中😀e\u{301}";
    for (value, cursor, anchor) in [
        (text_value(short), 5, 4),
        (text_value(short), 4, 5),
        (text_value(short), u32::MAX, 0),
        (text_value(short), 0, u32::MAX),
        (Value::from("plain string"), 0, 0),
    ] {
        let error = surrounding(&proxy, value, cursor, anchor)
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            zbus::Error::MethodError(name, _, _)
                if name.as_str() == "org.freedesktop.DBus.Error.InvalidArgs"
        ));
        assert_eq!(engine.get().await.session.context(), "原上下文");
    }
}

#[tokio::test]
async fn password_property_precedes_keys_sent_without_waiting_for_its_reply() {
    let bus = TestBus::new().await;
    let learning = Arc::new(Learning::new(false));
    let (proxy, engine) = bus
        .engine(
            &Arc::default(),
            1,
            Session::new(decoder(FIXTURE), Some(learning.clone())),
        )
        .await;
    for _ in 0..200 {
        proxy
            .set_property("ContentType", (0_u32, 0_u32))
            .await
            .unwrap();
        let message = Message::method_call(proxy.path(), "Set")
            .unwrap()
            .destination(proxy.destination())
            .unwrap()
            .interface("org.freedesktop.DBus.Properties")
            .unwrap()
            .build(&(
                Engine::name(),
                "ContentType",
                Value::from((INPUT_PURPOSE_PASSWORD, 0_u32)),
            ))
            .unwrap();
        bus.client.send(&message).await.unwrap();
        assert!(!key(&proxy, u32::from(b'n')).await);
        let engine = engine.get().await;
        assert!(engine.sensitive);
        assert!(engine.session.input().is_empty());
        assert!(engine.session.context().is_empty());
    }
    assert_eq!(learning.revision(), 0);
}

#[tokio::test]
async fn ordered_properties_keep_get_set_errors_and_are_removed_with_the_engine() {
    let bus = TestBus::new().await;
    let (proxy, _) = bus
        .engine(&Arc::default(), 1, Session::new(decoder(FIXTURE), None))
        .await;
    assert!(proxy.get_property::<bool>("FocusId").await.unwrap());
    assert!(
        proxy
            .get_property::<bool>("ActiveSurroundingText")
            .await
            .unwrap()
    );
    let properties = Proxy::new(
        &bus.client,
        proxy.destination(),
        proxy.path(),
        "org.freedesktop.DBus.Properties",
    )
    .await
    .unwrap();
    let all: HashMap<String, OwnedValue> =
        properties.call("GetAll", &(Engine::name(),)).await.unwrap();
    assert_eq!(all.len(), 2);
    assert!(bool::try_from(&all["FocusId"]).unwrap());
    let empty: HashMap<String, OwnedValue> = properties
        .call("GetAll", &(Service::name(),))
        .await
        .unwrap();
    assert!(empty.is_empty());
    for (interface, property, value, expected) in [
        (
            Engine::name().as_str(),
            "FocusId",
            Value::from(false),
            "UnknownProperty",
        ),
        (
            Engine::name().as_str(),
            "ContentType",
            Value::from("bad"),
            "zbus.Error",
        ),
        (
            "org.example.Unknown",
            "ContentType",
            Value::from((0_u32, 0_u32)),
            "UnknownInterface",
        ),
    ] {
        let error = properties
            .call::<_, _, ()>("Set", &(interface, property, value))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, zbus::Error::MethodError(name, _, _) if name.as_str().ends_with(expected)),
            "{property}: {error}; expected {expected}"
        );
    }
    let service = Proxy::new(
        &bus.client,
        proxy.destination(),
        proxy.path(),
        Service::name(),
    )
    .await
    .unwrap();
    service.call::<_, _, ()>("Destroy", &()).await.unwrap();
    assert!(
        properties
            .call::<_, _, HashMap<String, OwnedValue>>("GetAll", &(Service::name(),))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn surrounding_updates_publish_the_menu_used_by_space_digits_and_clicks() {
    let bus = TestBus::new().await;
    for (id, (changed, selection)) in [false, true]
        .into_iter()
        .flat_map(|changed| (0..3).map(move |selection| (changed, selection)))
        .enumerate()
    {
        let queue = Arc::default();
        let (proxy, engine) = bus
            .engine(&queue, id as u64, Session::new(decoder(FIXTURE), None))
            .await;
        let mut signals = proxy.receive_all_signals().await.unwrap();
        type_text(&proxy, "ni").await;
        take_job(&queue)
            .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
            .await
            .unwrap();
        assert!(key(&proxy, KEYSYM_DOWN).await);
        let shown = barrier(&mut signals, engine.signal_emitter()).await;
        let before = engine.get().await.session.snapshot();
        let generation = engine.get().await.generation.load(Ordering::Acquire);
        let context = if changed { "新前文" } else { "" };
        surrounding(
            &proxy,
            text_value(context),
            context.chars().count() as u32,
            context.chars().count() as u32,
        )
        .await
        .unwrap();
        let updates = barrier(&mut signals, engine.signal_emitter()).await;
        let pending = if changed {
            assert!(
                updates
                    .iter()
                    .any(|message| member(message) == "UpdateLookupTable")
            );
            assert_eq!(engine.get().await.cursor, 0);
            assert!(
                engine
                    .get_mut()
                    .await
                    .session
                    .apply_candidates(
                        before.revision,
                        before.candidates,
                        &crate::model::Promotion::for_test(Some(1), &[])
                    )
                    .is_none()
            );
            Some(take_job(&queue))
        } else {
            assert!(updates.is_empty());
            let engine = engine.get().await;
            assert_eq!(engine.cursor, 1);
            assert_eq!(engine.session.revision(), before.revision);
            assert_eq!(engine.generation.load(Ordering::Acquire), generation);
            assert_eq!(engine.session.candidates(), before.candidates);
            assert!(queue.pending.lock().unwrap().is_empty());
            None
        };
        let published = if changed { &updates } else { &shown };
        let table = published
            .iter()
            .rev()
            .find(|message| member(message) == "UpdateLookupTable")
            .unwrap();
        let (value, visible): (OwnedValue, bool) = table.body().deserialize().unwrap();
        assert!(visible);
        let table = Structure::try_from(value).unwrap();
        let cursor = u32::try_from(&table.fields()[3]).unwrap() as usize;
        let candidates = Array::try_from(&table.fields()[7]).unwrap();
        let index = if selection == 0 { cursor } else { 1 };
        let expected = text(&candidates.inner()[index]);
        match selection {
            0 => assert!(key(&proxy, KEYSYM_SPACE).await),
            1 => assert!(key(&proxy, KEYSYM_DIGIT_1 + 1).await),
            _ => proxy
                .call::<_, _, ()>("CandidateClicked", &(1_u32, MOUSE_BUTTON_LEFT, 0_u32))
                .await
                .unwrap(),
        }
        assert_eq!(committed(&mut signals).await, expected);
        if let Some(pending) = pending {
            pending
                .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
                .await
                .unwrap();
            assert!(
                barrier(&mut signals, engine.signal_emitter())
                    .await
                    .is_empty()
            );
        }
    }
}

#[tokio::test]
async fn english_mode_passes_keys_through_and_cancels_late_ranking() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let learning = Arc::new(Learning::new(false));
    let session = Session::new(decoder(FIXTURE), Some(learning.clone()));
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    assert!(key(&proxy, b'n'.into()).await);
    let pending = take_job(&queue);
    assert!(wait_lookup(&mut signals).await);
    assert!(key_with(&proxy, KEYSYM_SPACE, MODIFIER_CONTROL).await);
    assert_eq!(committed(&mut signals).await, "n");
    surrounding(&proxy, text_value("private"), 7, 7)
        .await
        .unwrap();
    for byte in b"English https://Example.com/a?x=10 curl -I URL\t\n" {
        assert!(!key(&proxy, u32::from(*byte)).await);
    }
    {
        let engine = engine.get().await;
        assert!(!engine.chinese);
        assert!(engine.session.input().is_empty());
        assert!(engine.session.context().is_empty());
    }
    assert_eq!(learning.revision(), 0);
    pending
        .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
        .await
        .unwrap();
    let late = barrier(&mut signals, engine.signal_emitter()).await;
    assert!(late.is_empty(), "late ranking restored English composition");
}

#[tokio::test]
async fn queue_keeps_each_engines_latest_job_in_arrival_order() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let mut engines = Vec::new();
    for id in 1..=3 {
        let session = Session::new(decoder(FIXTURE), None);
        engines.push(bus.engine(&queue, id, session).await.0);
    }
    let started = |path: &str, input: &str| (path.to_owned(), input.to_owned());
    assert!(key(&engines[0], b'n'.into()).await);
    let first = take_job(&queue);
    assert_eq!(first.snapshot.input, "n");
    for (engine, byte) in [(1, b'n'), (2, b'n'), (1, b'i'), (0, b'i')] {
        assert!(key(&engines[engine], byte.into()).await);
    }
    let expected = [
        started("/test/engine/2", "ni"),
        started("/test/engine/3", "n"),
        started("/test/engine/1", "ni"),
    ];
    let pending: Vec<_> = queue
        .pending
        .lock()
        .unwrap()
        .iter()
        .map(|job| started(job.path.as_str(), &job.snapshot.input))
        .collect();
    assert_eq!(pending, expected);
}

#[tokio::test]
async fn ranking_queue_stays_bounded_across_engine_lifetimes() {
    let bus = TestBus::new().await;
    let queue = Arc::default();
    let (first, _) = bus
        .engine(&queue, 0, Session::new(decoder(FIXTURE), None))
        .await;
    assert!(key(&first, b'n'.into()).await);
    let _first = take_job(&queue);
    for id in 1..=(MAX_PENDING_JOBS as u64 * 2 + 11) {
        let (proxy, _) = bus
            .engine(&queue, id, Session::new(decoder(FIXTURE), None))
            .await;
        assert!(key(&proxy, b'n'.into()).await);
        if id % 2 == 0 {
            let service = Proxy::new(
                &bus.client,
                bus.connection.unique_name().unwrap(),
                proxy.path(),
                "org.freedesktop.IBus.Service",
            )
            .await
            .unwrap();
            service.call::<_, _, ()>("Destroy", &()).await.unwrap();
        }
        assert!(queue.pending.lock().unwrap().len() <= MAX_PENDING_JOBS);
    }
    let pending = queue.pending.lock().unwrap();
    assert_eq!(pending.len(), MAX_PENDING_JOBS);
    assert!(pending.iter().all(RankJob::current));
}

#[tokio::test]
async fn lifecycle_events_cancel_late_ranking() {
    let bus = TestBus::new().await;
    for (id, action) in [
        "Reset", "FocusIn", "FocusOut", "Disable", "Password", "Destroy",
    ]
    .into_iter()
    .enumerate()
    {
        let queue = Arc::default();
        let id = 10 * (id as u64 + 1);
        let (proxy, engine) = bus
            .engine(&queue, id, Session::new(decoder(FIXTURE), None))
            .await;
        let mut signals = proxy.receive_all_signals().await.unwrap();
        assert!(key(&proxy, b'n'.into()).await);
        let pending = take_job(&queue);
        assert!(wait_lookup(&mut signals).await);
        match action {
            "Password" => {
                proxy
                    .set_property("ContentType", (INPUT_PURPOSE_PASSWORD, 0_u32))
                    .await
                    .unwrap();
                assert!(!wait_lookup(&mut signals).await);
                assert!(!key(&proxy, b'n'.into()).await);
            }
            "Destroy" => {
                let service = Proxy::new(
                    &bus.client,
                    bus.connection.unique_name().unwrap(),
                    proxy.path(),
                    "org.freedesktop.IBus.Service",
                )
                .await
                .unwrap();
                service.call::<_, _, ()>("Destroy", &()).await.unwrap();
                let call = proxy.call::<_, _, bool>("ProcessKeyEvent", &(0x6e_u32, 0_u32, 0_u32));
                assert!(call.await.is_err(), "destroyed engine still answers");
            }
            _ => {
                proxy.call::<_, _, ()>(action, &()).await.unwrap();
                assert!(!wait_lookup(&mut signals).await);
            }
        }
        pending
            .publish(&bus.connection, &Promotion::for_test(Some(1), &[]))
            .await
            .unwrap();
        let late = barrier(&mut signals, engine.signal_emitter()).await;
        assert!(late.is_empty(), "late ranking after {action}");
    }
}

#[tokio::test]
async fn publisher_failure_stops_ranking_and_reports_the_original_cause() {
    let bus = TestBus::new().await;
    let weights =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/models/sentence-model.safetensors");
    let decoder = decoder("...\n现\txian\t1000\n西安\txi an\t1\n西\txi\t100\n安\tan\t90\n");
    let mut session = Session::new(decoder.clone(), None);
    session.set_context("我去");
    session.insert("xian").unwrap();
    let queue = RankQueue::default();
    queue.submit(RankJob {
        path: OwnedObjectPath::try_from("/missing/engine").unwrap(),
        generation: Arc::default(),
        serial: 0,
        snapshot: session.snapshot(),
    });
    let model = Model::load(&weights, "cpu", None).unwrap();
    let cause = tokio::time::timeout(WAIT, queue.run(&bus.connection, model, decoder))
        .await
        .unwrap()
        .unwrap_err()
        .to_string();
    assert!(
        cause.starts_with("ranking publisher at /missing/engine: "),
        "{cause}"
    );
    assert!(
        cause.contains(&zbus::Error::InterfaceNotFound.to_string()),
        "{cause}"
    );
    assert!(queue.pending.lock().unwrap().is_empty());
}

#[tokio::test]
async fn neural_recall_reaches_the_panel_with_candidate_identity() {
    let bus = TestBus::new().await;
    let weights =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/models/sentence-model.safetensors");
    let learning = Arc::new(Learning::new(false));
    let decoder = decoder(
        "...\n西\txi\t1\n安\tan\t90\n喜\txi\t1000\n戏\txi\t1000\n系\txi\t1000\n夕\txi\t1000\n细\txi\t1000\n息\txi\t1000\n习\txi\t1000\n稀\txi\t1000\n希\txi\t1000\n吸\txi\t1000\n席\txi\t1000\n袭\txi\t1000\n悉\txi\t1000\n昔\txi\t1000\n惜\txi\t1000\n熄\txi\t1000\n",
    );
    let queue = Arc::new(RankQueue::default());
    let model = Model::load(&weights, "cpu", None).unwrap();
    let rank = queue.run(&bus.connection, model, decoder.clone());
    let mut expected = Session::new(decoder.clone(), Some(learning.clone()));
    expected.set_context("我去");
    expected.insert("xian").unwrap();
    assert!(
        !expected
            .candidates()
            .iter()
            .any(|candidate| candidate.text == "西安")
    );
    let mut snapshot = expected.snapshot();
    let promotion = Model::load(&weights, "cpu", None)
        .unwrap()
        .refine(&mut snapshot, &decoder, || true)
        .unwrap()
        .unwrap();
    assert!(
        expected
            .apply_candidates(snapshot.revision, snapshot.candidates, &promotion)
            .is_some()
    );
    assert_eq!(expected.candidates()[0].text, "西安");
    let mut session = Session::new(decoder, Some(learning));
    session.set_context("我去");
    session.insert("xia").unwrap();
    let (proxy, engine) = bus.engine(&queue, 1, session).await;
    let mut signals = proxy.receive_all_signals().await.unwrap();
    assert!(key(&proxy, b'n'.into()).await);
    assert!(wait_lookup(&mut signals).await); // Static candidates.
    tokio::select! {
        result = rank => panic!("ranking stopped: {result:?}"),
        visible = wait_lookup(&mut signals) => assert!(visible),
    }
    let engine = engine.get().await;
    assert_eq!(engine.session.input(), "xian");
    assert_eq!(engine.session.context(), "我去");
    let identity = |candidates: &[Candidate]| {
        candidates
            .iter()
            .map(|c| {
                (
                    c.text.clone(),
                    c.consumed,
                    c.source.clone(),
                    c.score.to_bits(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        identity(engine.session.candidates()),
        identity(expected.candidates())
    );
}
