//! Load and run a GGUF model from a local file path.
//!
//! Run with: `cargo run --release --example gguf_locally -p mistralrs`

use anyhow::Result;
use mistralrs::{
    GgufModelBuilder, PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole, TextMessages,
};

#[tokio::main]
async fn main() -> Result<()> {
    // We do not use any files from remote servers here, and instead load the
    // chat template from the specified file, and the tokenizer and model from a
    // local GGUF file at the path specified.
    // let model = GgufModelBuilder::new(
    //     "gguf_models/mistral_v0.1/",
    //     vec!["mistral-7b-instruct-v0.1.Q4_K_M.gguf"],
    // )
    // .with_chat_template("chat_templates/mistral.json")
    // .with_logging()
    // .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    // .build()
    // .await?;
    let model = GgufModelBuilder::new(
        r"C:\Users\Andrew\.lmstudio\models\lmstudio-community\Qwen3.8-27B-GGUF",
        vec!["Qwen3.8-27B-Q4_K_M.gguf"],
    )
    // .with_chat_template("chat_templates/mistral.json")
    .with_logging()
    // .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .build()
    .await?;

    let messages = TextMessages::new().add_message(
        TextMessageRole::User,
        // "Hello! How are you? Please write generic binary search function in Rust.",
        "What is our sun?",
    );

    let response = model.send_chat_request(messages).await?;

    println!("{}", response.choices[0].message.content.as_ref().unwrap());
    dbg!(
        response.usage.avg_prompt_tok_per_sec,
        response.usage.avg_compl_tok_per_sec
    );

    // Next example: Return some logprobs with the `RequestBuilder`, which enables higher configurability.
    let request = RequestBuilder::new().return_logprobs(true).add_message(
        TextMessageRole::User,
        "Please write a mathematical equation where a few numbers are added.",
    );

    let response = model.send_chat_request(request).await?;

    println!(
        "Logprobs: {:?}",
        &response.choices[0]
            .logprobs
            .as_ref()
            .unwrap()
            .content
            .as_ref()
            .unwrap()[0..3]
    );

    Ok(())
}

/*

  --- 19/11/2026


      Finished `release` profile [optimized] target(s) in 1m 54s
     Running `target\release\examples\gguf_locally.exe`
  INFO mistralrs_quant::utils::log: DType selected is BF16.
  INFO mistralrs_core::gguf::gguf_tokenizer: GGUF tokenizer model is `gpt2`, kind: `Bpe`, num tokens: 248320, num special tokens 276, num added tokens: 0, num merges: 247587, num scores: 0
  INFO mistralrs_core::pipeline::loaders::auto_device_map: Using automatic device mapping parameters: text[max_seq_len: 4096, max_batch_size: 1].
  INFO mistralrs_quant::utils::log: Model has 64 repeating layers.
  INFO mistralrs_quant::utils::log: Loading model according to the following repeating layer mappings:
  INFO mistralrs_quant::utils::log: Layers 0-63: cuda[0] (24 GB)
  INFO mistralrs_core::pipeline::normal: Loading model weights.
  INFO mistralrs_core::kv_cache::hybrid_cache: Reserved GDN deferred-state storage storage_bytes=56956608
  INFO mistralrs_core: mistral.rs version: 0.9.5
  INFO mistralrs_core: git revision: 9554799f6a42cef974c73cf6137df4df6de9d883
  INFO mistralrs_core: Preloaded 755 Candle CUDA PTX functions.
  INFO mistralrs_core: Pipeline input modalities are [📝 Text]
  INFO mistralrs_core: Pipeline output modalities are [📝 Text]
  INFO mistralrs_core::prefix_cacher: Prefix caching enabled (sequence-level, non-paged attention). Expect higher multi-turn throughput for both text and multimodal.
*/
