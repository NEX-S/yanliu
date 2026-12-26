//! The GNOME IBus boundary. Candidate windows are owned by GNOME Shell.
use crate::{
    Candidate, CandidateSource, Decoder, Session,
    learning::Learning,
    model::{Model, Promotion},
    session::SessionSnapshot,
};
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use zbus::{
    Connection, ObjectServer, interface,
    object_server::{Interface, SignalEmitter},
    zvariant::{OwnedObjectPath, OwnedValue, Structure, StructureBuilder, Value},
};

const BUS_NAME: &str = "org.freedesktop.IBus.Yanliu";
const FACTORY_PATH: &str = "/org/freedesktop/IBus/Factory";
const PAGE_SIZE: usize = 9;
type Attachments = HashMap<String, OwnedValue>;

/// IBus.PreeditFocusMode.CLEAR: drop the preedit when focus leaves.
const PREEDIT_MODE_CLEAR: u32 = 0;
/// IBus.ModifierType bits.
const MODIFIER_LOCK: u32 = 1 << 1;
const MODIFIER_CONTROL: u32 = 1 << 2;
const MODIFIER_MOD1: u32 = 1 << 3;
const MODIFIER_MOD2: u32 = 1 << 4;
const MODIFIER_MOD4: u32 = 1 << 6;
const MODIFIER_SUPER: u32 = 1 << 26;
const MODIFIER_HYPER: u32 = 1 << 27;
const MODIFIER_META: u32 = 1 << 28;
const MODIFIER_RELEASE: u32 = 1 << 30;
/// GTK InputPurpose values relayed by the IBus ContentType property.
const INPUT_PURPOSE_PASSWORD: u32 = 8;
const INPUT_PURPOSE_PIN: u32 = 9;
/// IBus InputHint bits (1 << 11, 1 << 12) that mark password-style entry.
const SENSITIVE_INPUT_HINTS: u32 = (1 << 11) | (1 << 12);
/// X keysyms; values below 0x100 are their Latin-1 code points.
const KEYSYM_SPACE: u32 = 0x20;
const KEYSYM_APOSTROPHE: u32 = 0x27;
const KEYSYM_DIGIT_0: u32 = 0x30;
const KEYSYM_DIGIT_1: u32 = 0x31;
const KEYSYM_DIGIT_9: u32 = 0x39;
const KEYSYM_UPPER_A: u32 = 0x41;
const KEYSYM_UPPER_Z: u32 = 0x5a;
const KEYSYM_LOWER_A: u32 = 0x61;
const KEYSYM_LOWER_H: u32 = 0x68;
const KEYSYM_LOWER_J: u32 = 0x6a;
const KEYSYM_LOWER_K: u32 = 0x6b;
const KEYSYM_LOWER_L: u32 = 0x6c;
const KEYSYM_LOWER_Z: u32 = 0x7a;
const KEYSYM_BACKSPACE: u32 = 0xff08;
const KEYSYM_RETURN: u32 = 0xff0d;
const KEYSYM_ESCAPE: u32 = 0xff1b;
const KEYSYM_HOME: u32 = 0xff50;
const KEYSYM_LEFT: u32 = 0xff51;
const KEYSYM_UP: u32 = 0xff52;
const KEYSYM_RIGHT: u32 = 0xff53;
const KEYSYM_DOWN: u32 = 0xff54;
const KEYSYM_PAGE_UP: u32 = 0xff55; // XK_Prior
const KEYSYM_PAGE_DOWN: u32 = 0xff56; // XK_Next
const KEYSYM_END: u32 = 0xff57;
const KEYSYM_DELETE: u32 = 0xffff;
/// GTK mouse button number reported by CandidateClicked.
const MOUSE_BUTTON_LEFT: u32 = 1;

fn text_value(text: &str) -> Value<'_> {
    let attributes = Value::new(("IBusAttrList", Attachments::new(), Vec::<Value<'_>>::new()));
    Value::new(("IBusText", Attachments::new(), text, attributes))
}

fn lookup_value(candidates: &[Candidate], cursor: usize) -> Value<'_> {
    let texts: Vec<_> = candidates.iter().map(|c| text_value(&c.text)).collect();
    Value::new((
        "IBusLookupTable",
        Attachments::new(),
        PAGE_SIZE as u32,
        cursor as u32,
        true,  // cursor visible
        false, // no wrap-around
        0_i32, // IBus.Orientation.HORIZONTAL
        texts,
        Vec::<Value<'_>>::new(), // default labels
    ))
}

/// Own the IBus bus name and serve the engine factory. `register` announces the
/// component on a private bus whose daemon did not start this service.
pub async fn serve(
    address: Option<&str>,
    register: bool,
    decoder: Arc<Decoder>,
    learning: Option<Arc<Learning>>,
    queue: Arc<RankQueue>,
) -> zbus::Result<Connection> {
    let builder = match address {
        Some(address) => zbus::connection::Builder::address(address)?,
        None => zbus::connection::Builder::ibus()?,
    };
    let factory = Factory {
        decoder,
        learning,
        queue,
        next_id: 0,
    };
    let connection = builder
        .name(BUS_NAME)?
        .serve_at(FACTORY_PATH, factory)?
        .serve_at(FACTORY_PATH, Service)?
        .build()
        .await?;
    if register {
        register_component(&connection).await?;
    }
    Ok(connection)
}

async fn register_component(connection: &Connection) -> zbus::Result<()> {
    let engines = vec![Value::from(
        StructureBuilder::new()
            .add_field("IBusEngineDesc")
            .add_field(Attachments::new())
            .add_field("yanliu")
            .add_field("砚流")
            .add_field("Local Mandarin input")
            .add_field("zh_CN")
            .add_field("GPL-3.0-or-later")
            .add_field("Yanliu contributors")
            .add_field("")
            .add_field("us")
            .add_field(80_u32)
            .add_field("")
            .add_field("砚")
            .add_field("")
            .add_field("")
            .add_field("")
            .add_field("0.1.0")
            .add_field("yanliu")
            .add_field("")
            .build()?,
    )];
    let component = Value::new((
        "IBusComponent",
        Attachments::new(),
        BUS_NAME,
        "Yanliu local Mandarin input",
        "0.1.0",
        "GPL-3.0-or-later",
        "Yanliu contributors",
        "",
        "",
        "yanliu",
        Vec::<Value<'_>>::new(),
        engines,
    ));
    connection
        .call_method(
            Some("org.freedesktop.IBus"),
            "/org/freedesktop/IBus",
            Some("org.freedesktop.IBus"),
            "RegisterComponent",
            &(component,),
        )
        .await?;
    Ok(())
}

struct RankJob {
    path: OwnedObjectPath,
    generation: Arc<AtomicU64>,
    serial: u64,
    snapshot: SessionSnapshot,
}

impl RankJob {
    fn current(&self) -> bool {
        self.generation.load(Ordering::Acquire) == self.serial
    }

    async fn publish(self, connection: &Connection, promotion: &Promotion) -> zbus::Result<()> {
        if !self.current() {
            return Ok(());
        }
        // Only Destroy removes an engine, and it made this job stale first.
        let interface = match connection
            .object_server()
            .interface::<_, Engine>(&self.path)
            .await
        {
            Ok(interface) => interface,
            Err(zbus::Error::InterfaceNotFound) if !self.current() => return Ok(()),
            Err(error) => return Err(error),
        };
        let mut engine = interface.get_mut().await;
        if self.current()
            && engine.session.apply_candidates(
                self.snapshot.revision,
                self.snapshot.candidates,
                promotion,
            ) == Some(true)
        {
            engine.publish(interface.signal_emitter()).await?;
        }
        Ok(())
    }
}

const MAX_PENDING_JOBS: usize = 32;

/// One consumer shares the model across engines. Queued paths do not keep the bus alive.
#[derive(Default)]
pub struct RankQueue {
    pending: Mutex<VecDeque<RankJob>>,
    ready: tokio::sync::Notify,
}

impl RankQueue {
    /// Replace each engine's job without losing its place in line.
    fn submit(&self, job: RankJob) {
        let mut pending = self.pending.lock().expect("ranking queue poisoned");
        pending.retain(|other| other.path == job.path || other.current());
        if let Some(slot) = pending.iter_mut().find(|other| other.path == job.path) {
            *slot = job;
        } else {
            if pending.len() == MAX_PENDING_JOBS {
                pending.pop_front();
            }
            pending.push_back(job);
        }
        self.ready.notify_one();
    }

    pub async fn run(
        &self,
        connection: &Connection,
        mut model: Model,
        decoder: Arc<Decoder>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        loop {
            let next = self
                .pending
                .lock()
                .expect("ranking queue poisoned")
                .pop_front();
            let Some(mut job) = next else {
                self.ready.notified().await;
                continue;
            };
            if !job.current() {
                continue;
            }
            // Await each CPU task before taking the next: no backlog in the blocking pool.
            let decoder = decoder.clone();
            let (returned, job, result) = tokio::task::spawn_blocking(move || {
                let result = model.refine(&mut job.snapshot, &decoder, || {
                    job.generation.load(Ordering::Acquire) == job.serial
                });
                (model, job, result)
            })
            .await?;
            model = returned;
            if let Some(promotion) = result.map_err(|e| format!("ranking inference failed: {e}"))? {
                let path = job.path.clone();
                job.publish(connection, &promotion)
                    .await
                    .map_err(|e| format!("ranking publisher at {path}: {e}"))?;
            }
        }
    }
}

struct Factory {
    decoder: Arc<Decoder>,
    learning: Option<Arc<Learning>>,
    queue: Arc<RankQueue>,
    next_id: u64,
}
#[interface(name = "org.freedesktop.IBus.Factory")]
impl Factory {
    async fn create_engine(
        &mut self,
        name: &str,
        #[zbus(object_server)] server: &ObjectServer,
    ) -> zbus::fdo::Result<OwnedObjectPath> {
        if name != "yanliu" {
            return Err(zbus::fdo::Error::InvalidArgs(format!(
                "Unknown engine: {name}"
            )));
        }
        let path =
            OwnedObjectPath::try_from(format!("/org/freedesktop/IBus/Engine/{}", self.next_id))
                .expect("numbered engine paths are valid");
        self.next_id += 1;
        let session = Session::new(self.decoder.clone(), self.learning.clone());
        server
            .at(&path, Engine::new(session, self.queue.clone()))
            .await?;
        server.at(&path, Service).await?;
        server.remove::<zbus::fdo::Properties, _>(&path).await?;
        server.at(&path, EngineProperties).await?;
        Ok(path)
    }
}

/// `org.freedesktop.IBus.Service`, served beside the factory and each engine.
struct Service;
// Not spawned, so no later call on this connection reaches a destroyed engine.
#[interface(name = "org.freedesktop.IBus.Service", spawn = false)]
impl Service {
    async fn destroy(
        &self,
        #[zbus(object_server)] server: &ObjectServer,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        let path = emitter.path();
        match server.interface::<_, Engine>(path).await {
            Ok(engine) => {
                // The lock waits out a publication in progress; later ones are stale.
                engine.get().await.invalidate();
                server.remove::<Engine, _>(path).await?;
            }
            Err(zbus::Error::InterfaceNotFound) => {
                server.remove::<Factory, _>(path).await?;
            }
            Err(error) => return Err(error.into()),
        }
        server.remove::<Service, _>(path).await?;
        Ok(())
    }
}

// zbus's automatic Properties interface spawns calls independently of Engine.
// ContentType must finish before the next key received on the connection.
struct EngineProperties;
impl EngineProperties {
    fn has_engine_properties(interface: &str) -> zbus::fdo::Result<bool> {
        match interface {
            "org.freedesktop.IBus.Engine" => Ok(true),
            "org.freedesktop.IBus.Service"
            | "org.freedesktop.DBus.Properties"
            | "org.freedesktop.DBus.Introspectable"
            | "org.freedesktop.DBus.Peer" => Ok(false),
            _ => Err(zbus::fdo::Error::UnknownInterface(interface.into())),
        }
    }
}
#[interface(name = "org.freedesktop.DBus.Properties", spawn = false)]
impl EngineProperties {
    async fn get(
        &self,
        interface_name: zbus::names::InterfaceName<'_>,
        property_name: &str,
        #[zbus(object_server)] server: &ObjectServer,
        #[zbus(connection)] connection: &Connection,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<OwnedValue> {
        if Self::has_engine_properties(interface_name.as_str())? {
            let engine = server.interface::<_, Engine>(emitter.path()).await?;
            if let Some(result) = engine
                .get()
                .await
                .get(property_name, server, connection, Some(&header), &emitter)
                .await
            {
                return result;
            }
        }
        Err(zbus::fdo::Error::UnknownProperty(property_name.into()))
    }
    #[allow(clippy::too_many_arguments)]
    async fn set(
        &self,
        interface_name: zbus::names::InterfaceName<'_>,
        property_name: &str,
        value: Value<'_>,
        #[zbus(object_server)] server: &ObjectServer,
        #[zbus(connection)] connection: &Connection,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        if Self::has_engine_properties(interface_name.as_str())? {
            let engine = server.interface::<_, Engine>(emitter.path()).await?;
            if let Some(result) = engine
                .get_mut()
                .await
                .set_mut(
                    property_name,
                    &value,
                    server,
                    connection,
                    Some(&header),
                    &emitter,
                )
                .await
            {
                return result;
            }
        }
        Err(zbus::fdo::Error::UnknownProperty(property_name.into()))
    }
    async fn get_all(
        &self,
        interface_name: zbus::names::InterfaceName<'_>,
        #[zbus(object_server)] server: &ObjectServer,
        #[zbus(connection)] connection: &Connection,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<HashMap<String, OwnedValue>> {
        if Self::has_engine_properties(interface_name.as_str())? {
            let engine = server.interface::<_, Engine>(emitter.path()).await?;
            return engine
                .get()
                .await
                .get_all(server, connection, Some(&header), &emitter)
                .await;
        }
        Ok(HashMap::new())
    }
    #[zbus(signal)]
    async fn properties_changed(
        emitter: &SignalEmitter<'_>,
        interface_name: zbus::names::InterfaceName<'_>,
        changed_properties: HashMap<&str, Value<'_>>,
        invalidated_properties: Vec<&str>,
    ) -> zbus::Result<()>;
}

struct Engine {
    session: Session,
    queue: Arc<RankQueue>,
    /// Advanced by every change that makes queued or running ranking stale.
    generation: Arc<AtomicU64>,
    /// The highlighted candidate.
    cursor: usize,
    sensitive: bool,
    chinese: bool,
}
impl Engine {
    fn new(session: Session, queue: Arc<RankQueue>) -> Self {
        Self {
            session,
            queue,
            generation: Arc::default(),
            cursor: 0,
            sensitive: false,
            chinese: true,
        }
    }
    fn invalidate(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::Release) + 1
    }

    async fn refresh(&mut self, emitter: &SignalEmitter<'_>) -> zbus::Result<()> {
        let serial = self.invalidate();
        self.cursor = 0;
        self.publish(emitter).await?;
        if !self.session.candidates().is_empty() {
            self.queue.submit(RankJob {
                path: emitter.path().to_owned().into(),
                generation: self.generation.clone(),
                serial,
                snapshot: self.session.snapshot(),
            });
        }
        Ok(())
    }
    fn page_start(&self) -> usize {
        self.cursor / PAGE_SIZE * PAGE_SIZE
    }
    // Composition exists only in Chinese, non-sensitive mode, so the panel
    // shows whatever the session holds.
    async fn publish(&self, emitter: &SignalEmitter<'_>) -> zbus::Result<()> {
        // A nonempty inline preedit can delete the application's selection
        // before CommitText. Keep composition in the panel until explicit commit.
        Self::update_preedit_text(emitter, text_value(""), 0, false, PREEDIT_MODE_CLEAR).await?;
        let input = self.session.input();
        let candidates = self.session.candidates();
        let auxiliary = if input.is_empty() {
            String::new()
        } else {
            let (before, after) = input.split_at(self.session.cursor());
            let mut text = format!("{before}▏{after}");
            if let Some(candidate) = candidates.get(self.cursor) {
                if candidate.source == CandidateSource::Completion {
                    text.push_str("；补全：包含未输入内容");
                } else {
                    if candidate.consumed < input.len() {
                        text.push_str("；部分转换：保留剩余拼音");
                    }
                    text.push_str(match candidate.source {
                        CandidateSource::Transposition { .. } => "；纠错：相邻字母换位",
                        CandidateSource::NeighborSubstitution { .. } => "；纠错：同排邻键替换",
                        CandidateSource::MissingLetter { .. } => "；纠错：补回漏键",
                        _ => "",
                    });
                }
            }
            text
        };
        Self::update_auxiliary_text(emitter, text_value(&auxiliary), !auxiliary.is_empty()).await?;
        Self::update_lookup_table(
            emitter,
            lookup_value(candidates, self.cursor),
            !candidates.is_empty(),
        )
        .await
    }
    /// Move the highlight; a late ranking result would reorder candidates under it.
    async fn navigate(
        &mut self,
        delta: isize,
        wrap: bool,
        emitter: &SignalEmitter<'_>,
    ) -> zbus::Result<()> {
        self.invalidate();
        self.session.browse();
        let count = self.session.candidates().len();
        if count > 0 {
            self.cursor = if wrap {
                (self.cursor as isize + delta).rem_euclid(count as isize) as usize
            } else {
                self.cursor.saturating_add_signed(delta).min(count - 1)
            };
        }
        self.publish(emitter).await
    }
    async fn clear(&mut self, emitter: &SignalEmitter<'_>) -> zbus::Result<()> {
        self.session.reset();
        self.refresh(emitter).await
    }
    async fn commit(emitter: &SignalEmitter<'_>, text: Option<String>) -> zbus::Result<()> {
        match text {
            Some(text) => Self::commit_text(emitter, text_value(&text)).await,
            None => Ok(()),
        }
    }
}
// Not spawned: focus and reset callbacks finish before later keys from the same connection.
#[interface(name = "org.freedesktop.IBus.Engine", spawn = false)]
impl Engine {
    async fn process_key_event(
        &mut self,
        keyval: u32,
        _keycode: u32,
        state: u32,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<bool> {
        // Modifier presses neither edit composition nor make ranking stale.
        if self.sensitive
            || state & MODIFIER_RELEASE != 0
            || matches!(keyval, 0xffe1..=0xffe5 | 0xffe7..=0xffec)
        {
            return Ok(false);
        }
        // Engine shortcuts take Ctrl with at most Caps Lock and Num Lock.
        let control_only = state & !(MODIFIER_LOCK | MODIFIER_MOD2) == MODIFIER_CONTROL;
        if control_only && keyval == KEYSYM_SPACE {
            Self::commit(&emitter, self.session.commit_raw()).await?;
            self.chinese = !self.chinese;
            self.clear(&emitter).await?;
            return Ok(true);
        }
        if !self.chinese {
            return Ok(false);
        }
        let count = self.session.candidates().len();
        if control_only && !self.session.input().is_empty() {
            let (delta, wrap) = match keyval {
                KEYSYM_LOWER_H => (-1, true),
                KEYSYM_LOWER_L => (1, true),
                KEYSYM_LOWER_K => (-(PAGE_SIZE as isize), false),
                KEYSYM_LOWER_J => (PAGE_SIZE as isize, false),
                _ => return Ok(false),
            };
            self.navigate(delta, wrap, &emitter).await?;
            return Ok(!self.session.candidates().is_empty());
        }
        if state
            & (MODIFIER_CONTROL
                | MODIFIER_MOD1
                | MODIFIER_MOD4
                | MODIFIER_SUPER
                | MODIFIER_HYPER
                | MODIFIER_META)
            != 0
        {
            return Ok(false);
        }
        let active = !self.session.input().is_empty();
        let revision = self.session.revision();
        let handled = match keyval {
            KEYSYM_LOWER_A..=KEYSYM_LOWER_Z
            | KEYSYM_UPPER_A..=KEYSYM_UPPER_Z
            | KEYSYM_APOSTROPHE
                if keyval != KEYSYM_APOSTROPHE || active =>
            {
                self.session
                    .insert(char::from(keyval as u8).encode_utf8(&mut [0; 4]))
                    .map_err(zbus::fdo::Error::InvalidArgs)?;
                true
            }
            KEYSYM_BACKSPACE if active => {
                self.session.backspace();
                true
            }
            KEYSYM_DELETE if active => {
                self.session.delete_forward();
                true
            }
            KEYSYM_LEFT if active => {
                self.session.move_cursor(-1);
                true
            }
            KEYSYM_RIGHT if active => {
                self.session.move_cursor(1);
                true
            }
            KEYSYM_HOME if active => {
                self.session.move_cursor(isize::MIN);
                true
            }
            KEYSYM_END if active => {
                self.session.move_cursor(isize::MAX);
                true
            }
            KEYSYM_UP | KEYSYM_DOWN | KEYSYM_PAGE_UP | KEYSYM_PAGE_DOWN if active => {
                let delta = match keyval {
                    KEYSYM_UP => -1,
                    KEYSYM_DOWN => 1,
                    KEYSYM_PAGE_UP => -(PAGE_SIZE as isize),
                    _ => PAGE_SIZE as isize,
                };
                self.navigate(delta, false, &emitter).await?;
                return Ok(true);
            }
            KEYSYM_ESCAPE if active => {
                self.session.cancel_input();
                true
            }
            KEYSYM_RETURN if active => {
                Self::commit(&emitter, self.session.commit_raw()).await?;
                true
            }
            KEYSYM_SPACE | KEYSYM_DIGIT_0..=KEYSYM_DIGIT_9 if active => {
                let index = match keyval {
                    KEYSYM_SPACE => Some(self.cursor),
                    KEYSYM_DIGIT_0 => None,
                    digit => Some(self.page_start() + (digit - KEYSYM_DIGIT_1) as usize),
                };
                match index.filter(|&index| index < count) {
                    Some(index) => {
                        Self::commit(&emitter, self.session.select(index)).await?;
                        true
                    }
                    // Without that candidate the key is literal: flush the raw
                    // input before the application receives it.
                    None => {
                        Self::commit(&emitter, self.session.commit_raw()).await?;
                        false
                    }
                }
            }
            0x21..=0x7e if (keyval as u8).is_ascii_punctuation() => {
                // Punctuation accepts only the highlighted candidate; a raw
                // remainder is committed as typed, without learning.
                Self::commit(&emitter, self.session.select(self.cursor)).await?;
                Self::commit(&emitter, self.session.commit_raw()).await?;
                let punctuation = match keyval as u8 {
                    b',' => '，',
                    b'.' => '。',
                    b'!' => '！',
                    b'?' => '？',
                    b':' => '：',
                    b';' => '；',
                    b'(' => '（',
                    b')' => '）',
                    b'[' => '【',
                    b']' => '】',
                    b'<' => '《',
                    b'>' => '》',
                    b'\\' => '、',
                    other => char::from(other),
                };
                let text = punctuation.to_string();
                self.session.append_context(&text);
                Self::commit(&emitter, Some(text)).await?;
                true
            }
            _ => return Ok(false),
        };
        if self.session.revision() != revision {
            self.refresh(&emitter).await?;
        } else {
            self.invalidate();
            self.publish(&emitter).await?;
        }
        Ok(handled)
    }
    async fn focus_in(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    async fn focus_in_id(
        &mut self,
        _path: &str,
        _client: &str,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    async fn focus_out(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    async fn focus_out_id(
        &mut self,
        _path: &str,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    async fn reset(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    async fn enable(
        &self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        // IBus 1.5.29 can focus the first client before reading ActiveSurroundingText.
        if self.chinese && !self.sensitive {
            Self::require_surrounding_text(&emitter).await?;
        }
        Ok(())
    }
    async fn disable(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.clear(&emitter).await?)
    }
    fn set_cursor_location(&self, _x: i32, _y: i32, _w: i32, _h: i32) {}
    fn set_capabilities(&self, _caps: u32) {}
    fn property_activate(&self, _name: &str, _state: u32) {}
    fn property_show(&self, _name: &str) {}
    fn property_hide(&self, _name: &str) {}
    async fn set_surrounding_text(
        &mut self,
        text: Value<'_>,
        cursor: u32,
        anchor: u32,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        if self.sensitive || !self.chinese {
            return Ok(());
        }
        // IBusText serializes as (type name, attachments, text, attributes).
        if *text.value_signature() != "(sa{sv}sv)" {
            return Err(zbus::fdo::Error::InvalidArgs(
                "expected IBusText (sa{sv}sv)".into(),
            ));
        }
        let invalid =
            |error: zbus::zvariant::Error| zbus::fdo::Error::InvalidArgs(error.to_string());
        let fields = Structure::try_from(text).map_err(invalid)?;
        let text = <&str>::try_from(&fields.fields()[2]).map_err(invalid)?;
        if cursor.max(anchor) as usize > text.chars().count() {
            return Err(zbus::fdo::Error::InvalidArgs(
                "surrounding cursor exceeds Unicode character count".into(),
            ));
        }
        // Replacement starts at the earlier end of the selection in either direction.
        let end = text
            .char_indices()
            .nth(cursor.min(anchor) as usize)
            .map_or(text.len(), |(index, _)| index);
        if self.session.set_context(&text[..end]) {
            self.refresh(&emitter).await?;
        }
        Ok(())
    }
    async fn candidate_clicked(
        &mut self,
        index: u32,
        button: u32,
        _state: u32,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        if button == MOUSE_BUTTON_LEFT && (index as usize) < PAGE_SIZE {
            let index = self.page_start() + index as usize;
            Self::commit(&emitter, self.session.select(index)).await?;
            self.refresh(&emitter).await?;
        }
        Ok(())
    }
    async fn page_up(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self
            .navigate(-(PAGE_SIZE as isize), false, &emitter)
            .await?)
    }
    async fn page_down(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.navigate(PAGE_SIZE as isize, false, &emitter).await?)
    }
    async fn cursor_up(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.navigate(-1, false, &emitter).await?)
    }
    async fn cursor_down(
        &mut self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        Ok(self.navigate(1, false, &emitter).await?)
    }
    #[zbus(property)]
    fn focus_id(&self) -> bool {
        true
    }
    #[zbus(property)]
    fn active_surrounding_text(&self) -> bool {
        true
    }
    #[zbus(property)]
    async fn set_content_type(
        &mut self,
        value: (u32, u32),
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        let (purpose, hints) = value;
        self.sensitive = matches!(purpose, INPUT_PURPOSE_PASSWORD | INPUT_PURPOSE_PIN)
            || hints & SENSITIVE_INPUT_HINTS != 0;
        if self.sensitive {
            self.clear(&emitter).await?;
        }
        Ok(())
    }
    #[zbus(signal)]
    async fn update_preedit_text(
        emitter: &SignalEmitter<'_>,
        text: Value<'_>,
        cursor_pos: u32,
        visible: bool,
        mode: u32,
    ) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn update_auxiliary_text(
        emitter: &SignalEmitter<'_>,
        text: Value<'_>,
        visible: bool,
    ) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn update_lookup_table(
        emitter: &SignalEmitter<'_>,
        table: Value<'_>,
        visible: bool,
    ) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn commit_text(emitter: &SignalEmitter<'_>, text: Value<'_>) -> zbus::Result<()>;
    #[zbus(signal)]
    async fn require_surrounding_text(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

#[cfg(test)]
mod tests;
