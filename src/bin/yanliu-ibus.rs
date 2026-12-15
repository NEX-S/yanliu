#[path = "yanliu-ibus/config.rs"]
mod config;
use std::sync::Arc;
use tokio::signal::unix::{SignalKind, signal};
use yanliu::{
    Decoder, Dictionary, ibus,
    learning::{self, LearningWriter},
    model::Model,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args = <config::Args as clap::Parser>::parse();
    let settings = config::Settings::resolve(&args)?;
    eprintln!(
        "yanliu config: {}; {} candidate promotion; learning_enabled={}, contextual_learning={}",
        args.config
            .as_ref()
            .map_or_else(|| "defaults + CLI".to_owned(), |p| p.display().to_string()),
        settings.device,
        settings.learning_enabled,
        settings.contextual_learning
    );
    let dictionary = tokio::task::spawn_blocking(move || {
        Dictionary::load_dir(
            settings.data_dir.join("dictionaries"),
            settings.user_dictionary.as_deref(),
        )
    });
    let model = Model::load(
        &settings.model,
        &settings.device,
        settings.runtime_dir.as_deref(),
    );
    let decoder = Arc::new(Decoder::new(dictionary.await??));
    let model = model?;
    let (failure, failed) = tokio::sync::oneshot::channel();
    let mut learning_writer = if settings.learning_enabled {
        let directory = learning::state_directory()?;
        Some(LearningWriter::start(
            &directory,
            settings.contextual_learning,
            move |cause| {
                // The final flush reports its own error after the receiver has gone away.
                let _ = failure.send(cause);
            },
        )?)
    } else {
        None
    };
    let learning = learning_writer
        .as_ref()
        .map(|writer| writer.learning.clone());
    let queue = Arc::new(ibus::RankQueue::default());
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let connection = ibus::serve(
        args.ibus_address.as_deref(),
        args.register,
        decoder.clone(),
        learning,
        queue.clone(),
    )
    .await?;
    eprintln!("Yanliu IBus factory ready");
    let result: Result<()> = tokio::select! {
        result = queue.run(&connection, model, decoder) => result,
        cause = failed, if learning_writer.is_some() => Err(cause.unwrap_or_else(|e| e.to_string()).into()),
        _ = connection.closed() => Err("IBus connection closed".into()),
        _ = terminate.recv() => Ok(()),
        _ = interrupt.recv() => Ok(()),
    };
    // The ranking future can no longer publish. Stop input before the final flush.
    let closed = connection.close().await;
    let flushed = learning_writer
        .as_mut()
        .map_or(Ok(()), LearningWriter::finish);
    result?;
    closed?;
    Ok(flushed?)
}
