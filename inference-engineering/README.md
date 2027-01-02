# Foundations of inference engineering: course outline

Inference engineering is the work of running a trained model for real users so that it is fast, affordable and reliable. This course teaches it in 8 modules and 34 lessons, followed by a final project.

## Course at a glance

![Course map: modules 0 to 2 explain one request, 3 and 4 serve many users, 5 and 6 make it faster and cheaper, and 7 runs it in production. An advanced course comes later.](images/course-map.png)

**Who it is for:** engineering students who know Python and how to multiply a matrix by a vector. Everything about language models is explained from the start. No GPU, CUDA or Kubernetes experience is needed.

**By the end, you can:**

- Explain what happens between pressing send and seeing the last word of an answer.
- Calculate whether a model fits on a GPU, and the most tokens per second it could produce.
- Serve a model with vLLM and explain what its main settings change.
- Find the bottleneck, choose a fix, and prove with measurements that it worked.
- Plan a service for a given number of users and estimate its cost per million tokens.

**One example runs through the course:** a help-desk chatbot for a hotel booking platform. It starts with one guest asking one question. When the holiday sale opens, hundreds of guests arrive together, and each module fixes the next thing that breaks.

**Pace:** three lessons a week takes about 12 weeks.

**Equipment:** Modules 0 to 6 are planned for a small model on the free GPU in Google Colab. The Nvidia T4 often offered there is on [vLLM’s supported list](https://raw.githubusercontent.com/vllm-project/vllm/v0.33.0rc3/docs/getting_started/installation/gpu.cuda.inc.md), but [Colab does not guarantee a free GPU](https://research.google.com/colaboratory/faq.html). Module 7 runs on a laptop. The labs still need a trial run before any lesson is recorded.

## Modules and lessons

Every lesson answers a question left open by the one before it. Each finished lesson gets its own folder, such as `module-0/01-attention/`, and is linked from its table below.

### Module 0: The model we will serve

Our chatbot runs on a language model, and today’s language models are transformers. Before we can make one fast, we need to know what it calculates.

| Lesson | Question | What it covers |
| --- | --- | --- |
| [0.1 Attention](module-0/01-attention/README.md) ([video, 14 min 50 s](module-0/01-attention/video.mp4)) | How can a word look back at every earlier word? | Embeddings, what earlier models lacked (fixed windows, RNNs and LSTMs), query, key and value, attention scores, a full worked example |
| 0.2 Inside a transformer | What are the billions of parameters doing? | Multiple heads, causal mask, positions, feed-forward layer, residual connections, stacking blocks, counting parameters |
| 0.3 From text to tokens and back | How does the model read a question and pick a word? | Tokenizer, token IDs, embeddings, chat templates, logits, temperature, top-k and top-p |

**Hands-on:** compute attention for a three-word sentence in PyTorch, then count the parameters of a small open model from its config file.

### Module 1: The life of one request

The chatbot works for one guest, but the answer feels slow. First we find out where the time goes.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 1.1 What inference engineering is | Why is running a model a job of its own? | Training and inference compared, the three layers (runtime, infrastructure, tooling), when an API is enough and when to host your own |
| 1.2 Prefill and decode | Why is there a pause before the first word? | The generation loop, reading the prompt in parallel, writing one token at a time, stop conditions, streaming |
| 1.3 Measuring speed | What does “fast” mean? | Time to first token, time between tokens, total latency, throughput, P50 and P99, why averages hide slow answers, latency targets |

**Hands-on:** run a small model in Colab, time prefill and decode separately, and plot both as the prompt grows.

### Module 2: What the GPU can and cannot do

We know which stage is slow. Now we find the physical limit behind it, using arithmetic you can do before renting any hardware.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 2.1 Just enough about the GPU | Why not use a CPU? | Many calculations at once, GPU memory, bandwidth (how fast that memory can be read), the numbers that matter on a spec sheet |
| 2.2 Will the model fit? | How much memory does a model need? | FP32, FP16, BF16, INT8 and INT4, bytes per parameter, memory for weights, cache and working space |
| 2.3 Waiting for maths or for memory | Why does decode leave the GPU half idle? | Operations and bytes moved, compute-bound and memory-bound work, the speed ceiling for decode |
| 2.4 From Python to the GPU | Who tells the GPU what to do? | CUDA, what a kernel is, how PyTorch uses kernels, FlashAttention as an example of a faster kernel, reading a simple profiler trace |

**Worked example for 2.3:** a model with 1.5 billion parameters in FP16 takes 3 GB. A T4 reads [300 GB per second](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf). Writing one token at a time needs one full read of the weights per token, so one user can never get more than 300 ÷ 3 = 100 tokens per second.

**Hands-on:** predict the memory and top decode speed of your model, measure both, and explain the gap.

### Module 3: The KV cache

For every new word, the simple loop recalculates attention for all the old words. Saving that work makes decode practical, but it creates a new memory problem.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 3.1 Why we need a KV cache | What is being calculated again and again? | Repeated work in the loop, which values stay the same, storing keys and values, cost with and without the cache |
| 3.2 The price of the cache | How many conversations fit on one GPU? | The cache size formula, growth with prompt length and users, what runs out first |
| 3.3 Models with a smaller cache | Can the model itself need less? | Multi-query, grouped-query and multi-head latent attention, sliding windows, quality trade-offs |

**Cache size per token** = 2 × layers × KV heads × size of each head × bytes per number. For a model with 32 layers, 8 KV heads, a head size of 128 and FP16, this is 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or 128 KiB. A conversation of 8,192 tokens then needs 1 GiB.

**Hands-on:** add a KV cache to a small generation loop, check that the output is identical, and measure the speed-up.

### Module 4: Serving many users

The holiday sale opens and hundreds of guests send questions together. Handling them one by one leaves most of the GPU unused.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 4.1 Batching | Why not answer several guests at once? | Sharing one read of the weights, padding, latency against throughput, waiting for the longest answer |
| 4.2 Continuous batching | Why should a finished request hold a seat? | Adding and removing requests at every step, comparison with static batching |
| 4.3 PagedAttention | Why does memory run out while much of it is empty? | Reserved but unused space, fragmentation, fixed-size blocks, the block table, sharing blocks |
| 4.4 Scheduling | Why does one long prompt freeze everyone else? | Queues, admission, chunked prefill, pausing requests, fairness |
| 4.5 Prefix caching | Why read the same booking and refund rules for every question? | Shared system prompts, block matching, the radix tree, ordering a prompt to get more cache hits, privacy between users |
| 4.6 Serving with vLLM | How do these parts look in a real engine? | API server, scheduler, cache manager, workers, the main settings and which earlier lesson each belongs to |

**Hands-on:** write a small continuous-batching simulator. Then serve a model with vLLM and compare 1, 4 and 16 users.

### Module 5: Making the model itself faster

The GPU is now well shared. To go further, we reduce the bytes moved for each token, or the number of slow steps.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 5.1 Quantization | Can we store each weight in fewer bits? | Scale and zero point by hand, rounding error, one scale for a whole tensor or for each channel |
| 5.2 Quantization in practice | Which method should I choose? | GPTQ, AWQ, SmoothQuant, FP8, GGUF, quantizing weights, activations and the KV cache |
| 5.3 Checking quality | Is the smaller model still good? | Building a test set, comparing with the original, tasks that break first, deciding what loss is acceptable |
| 5.4 Speculative decoding | Can we write several tokens in one step? | Draft model, checking guesses together, acceptance rate, why the output quality is preserved |
| 5.5 Better guessing, and when it fails | Why did speculation make the service slower? | N-gram guesses, EAGLE, multi-token prediction, the effect of batch size and low acceptance |
| 5.6 Structured output and LoRA | How do we serve exact formats and many custom versions? | JSON output through token masks, LoRA adapters, many adapters on one base model |

**Hands-on:** serve a 4-bit version of your model, compare memory, speed and quality with the original, then test speculative decoding at low and high load.

### Module 6: Benchmarks, tuning and cost

We now have many possible improvements. This module shows which ones help our chatbot, and what each answer costs.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 6.1 Honest benchmarks | Why do two benchmarks of one model disagree? | Realistic prompt and answer lengths, warm-up, fixed users against fixed arrival rate, percentiles, goodput (requests that meet the latency target) |
| 6.2 Tuning step by step | Which setting should I change first? | Baseline, naming the bottleneck, changing one thing at a time, keeping a record |
| 6.3 Choosing an engine | vLLM, SGLang, TensorRT-LLM or llama.cpp? | Strengths of each, hardware support, a fair comparison, when a laptop is enough |
| 6.4 When one GPU is not enough | Add another copy, or split the model? | More copies for more users, splitting for a model that does not fit, the idea of tensor and pipeline parallelism, the time GPUs spend talking to each other |
| 6.5 Capacity and cost | How many GPUs do we need on sale day? | Arrival rate, queues, spare capacity, cost per million tokens, hosting against paying for an API |

**Hands-on:** tune your server towards a latency target, then write a one-page report that another student can reproduce.

### Module 7: Running it in production

A fast server on your machine is not yet a service. It has to start, grow, recover and stay safe when nobody is watching.

| Lesson | Question | What it covers |
| --- | --- | --- |
| 7.1 Containers and Kubernetes | How do we run the same server anywhere? | Docker images, model files, giving a container a GPU, health checks, slow starts |
| 7.2 Scaling up and down | How do we handle a sudden crowd without paying all night? | Running several copies of the server, sharing requests between them, why a guest’s next message should reach the copy that holds their cache, choosing a scaling signal, warm spare servers, scaling to zero |
| 7.3 Monitoring and debugging | Answers became slow at 10 a.m. Why? | Key metrics, dashboards, logs and traces, practice incidents for latency, memory and throughput |
| 7.4 Reliability, safety and release | How do we change a live model safely? | Timeouts, retries, rate limits, access control, protecting user data, gradual release, rollback |

**Hands-on:** deploy a small model on a laptop Kubernetes cluster, add a dashboard, and find the cause of a fault planted for you.

## Final project

Plan, build and defend the booking chatbot service for sale day.

1. Set the targets: expected users, prompt and answer lengths, a latency target and a budget.
2. Choose a model, and calculate its memory needs and speed ceiling.
3. Serve it and record a baseline.
4. Make at least two improvements, and measure speed and answer quality after each one.
5. Present the number of GPUs needed, the cost per million tokens and what would fail first.

The result is a code repository with a report that someone else can reproduce.

## Kept for the advanced course

The foundations course explains what kernels and parallelism are and when they matter. The advanced course teaches how they work inside, and how to build with them.

| Topic | What it covers |
| --- | --- |
| GPU architecture in depth | Tensor cores, the levels of on-chip memory, GPU generations, the roofline model |
| CUDA, kernels and profiling | Compiled graphs, detailed profiling, writing your own kernel with Triton |
| FlashAttention | Computing attention in small tiles so that less data moves, with the same answer |
| Parallelism | Tensor and pipeline parallelism step by step, expert parallelism, mixture-of-experts models, and the links between GPUs |
| Separating prefill and decode | Separate GPU groups for each stage, and moving the KV cache between them |
| Cache-aware routing | Sending a request to the server that already holds its prefix, and moving the cache to CPU memory or disk |

Further topics could follow:

- Serving image, speech, video and embedding models
- Inference on laptops and phones
- Serving AI agents and reasoning models
- Reading the vLLM source code and making a first contribution

## How existing courses teach this

All nine courses, books and guides compared here teach the KV cache, batching and quantization, so those form the centre of this course. The counts come from their published syllabuses or contents pages, not from taking the full courses.

| Topic | Covered by (of 9) | Where it is here |
| --- | --- | --- |
| KV cache | 9 | Module 3 |
| Batching | 9 | Module 4 |
| Quantization | 9 | Module 5 |
| Measuring and benchmarking | 8 | Modules 1 and 6 |
| Speculative decoding | 7 | Module 5 |
| Splitting a model across GPUs | 6 | Module 6, then the advanced course |
| Prefix caching | 5 | Module 4 |
| Separating prefill and decode | 5 | Advanced course |

They differ most in order and depth:

| Source | How it teaches | What this course takes from it |
| --- | --- | --- |
| [Inference Engineering, Baseten’s book](https://www.baseten.co/inference-engineering/llms.txt) | Needs and metrics, models, hardware, software, techniques, then production | Metrics early, and bottleneck arithmetic before any technique |
| [System Design Academy](https://www.systemdesign.academy/inference-engineering) | 83 lessons from zero, most with a lab, and a closing project on cost | A beginner start, and a project that ends in a cost |
| [Inference Academy](https://inferenceacademy.com/inference-engineering) | Nine stages, including debugging practice and building an engine | Practice incidents in Module 7 |
| [Foundations, inference-engineering.xyz](https://www.inference-engineering.xyz/course/foundations) | Nine units that follow one model from text to measurement | One example throughout, with sums done by hand |
| [Efficiently Serving LLMs, DeepLearning.AI](https://deeplearning.ai/short-courses/efficiently-serving-llms) | Builds generation, batching, continuous batching and quantization in code | Writing a small version before using a real engine |
| [Fast & Efficient LLM Inference with vLLM, DeepLearning.AI](https://www.deeplearning.ai/short-courses/fast-and-efficient-llm-inference-with-vllm/) | Compress a model, serve it, then benchmark it | Quality checks right after quantization |
| [LLM inference seminar by Jonas Geiping](https://jonasgeiping.github.io/teaching/llm-inference-seminar/) | Starts at the KV cache and ends with the design of a whole engine | Scheduling and structured output as lessons of their own |
| [BentoML’s LLM Inference Handbook](https://deepwiki.com/bentoml/llm-inference-handbook) | Basics, optimization, then infrastructure and operations | Operations after optimization |
| [Inference Internals Cohort](https://www.9infer.com/cohort) | Four advanced weeks that begin with transformer arithmetic | Predict a number first, then measure it |

University courses go deeper but expect more background. Stanford’s [CS336](https://cs336.stanford.edu) teaches GPUs, kernels and parallelism before its inference lecture. MIT’s [6.5940](https://hanlab.mit.edu/courses/2026-fall-65940) puts pruning and quantization first, and has a lab on running a model on a laptop. UC San Diego’s [CSE 291A](https://cseweb.ucsd.edu/~yiying/cse291a-fall26/reading/) connects inference with AI agents.

**Two choices made here:**

- Several of these sources assume you already know transformers. Module 0 is added so that this course can be followed on its own.
- Kernels and parallelism get one introductory lesson each, and their inner workings are kept for an advanced course. A beginner needs to know when they matter, but can run a good service without building them.

**Link to jobs:** a [review of ten inference engineer postings](https://www.masaischool.com/blog/inference-engineer-role-skills-and-how-to-prepare/) found Python in all ten, vLLM and CUDA in nine, batching in eight, and quantization, KV cache and speculative decoding in seven each. Kubernetes appeared in five. None of the postings were in India, and CUDA’s high count is a good reason to continue to the advanced course if you want such a job.

## Other sources

- [What is inference engineering?, The Pragmatic Engineer](https://newsletter.pragmaticengineer.com/p/what-is-inference-engineering?triedRedirect=true): definition and when it becomes worthwhile
- [Chapter 0 of Inference Engineering](https://www.baseten.co/inference-engineering/book/00-inference.md): the three layers used in lesson 1.1
- [Efficient Inference with SGLang, DeepLearning.AI](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation): sharing a cache across users, and image generation
- [CS 349E, Stanford](https://bulletin.stanford.edu/course/cs-349e): a graduate course on large-scale inference systems
