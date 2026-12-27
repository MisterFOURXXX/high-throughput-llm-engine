# High-Throughput LLM Engine (Collective Communication Simulator)

> A deterministic, systems-level simulator for evaluating collective communication backends in multi-node LLM training and inference. It models NCCL (RDMA/InfiniBand), XDP (AF_XDP kernel-bypass), and Gloo (TCP/IP) using mathematical latency models — without real GPUs or LLMs — and includes infrastructure simulation, workload modeling, resource monitoring, and performance analysis.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Terraform](https://img.shields.io/badge/terraform-1.9.5-7b42bc.svg)](https://www.terraform.io/)
[![Kubernetes](https://img.shields.io/badge/kubernetes-%3E%3D1.27-326ce5.svg)](https://kubernetes.io/)
[![NCCL](https://img.shields.io/badge/NCCL-2.x-76b900.svg)](https://developer.nvidia.com/nccl)
[![XDP](https://img.shields.io/badge/XDP-AF__XDP-8a2be2.svg)](https://www.kernel.org/doc/html/latest/networking/af_xdp.html)
[![Gloo](https://img.shields.io/badge/Gloo-0.5-1877f2.svg)](https://github.com/facebookincubator/gloo)
[![Matplotlib](https://img.shields.io/badge/matplotlib-%3E%3D3.7-11557c.svg)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## Abstract

This repository studies the performance characteristics of collective communication backends used in multi-node Large Language Model (LLM) training and inference. It provides a deterministic, systems-level simulator that models **NCCL** (RDMA/InfiniBand), **XDP** (AF_XDP kernel-bypass), and **Gloo** (TCP/IP) using mathematical latency models derived from published empirical benchmarks (alpha-beta models), without requiring real GPUs, LLMs, or network packets. The work is positioned as systems research: it characterises the latency, CPU, memory, and tail-latency differences between the three backends, and operationalises them as a controlled, seeded, reproducible experiment across 50 iterations of a synthetic FSDP-style workload with four collectives (AllReduce, AllGather, ReduceScatter, Broadcast). 

**Key Contributions**

1. Four-Stage Simulation Pipeline: A deterministic, systems-level pipeline covering infrastructure, backend, workload, and resource monitoring without needing real GPUs, LLMs, or network packets.
2. Calibrated Alpha-Beta Latency Model: Mathematical latency models for NCCL (RDMA/InfiniBand), XDP (AF_XDP kernel-bypass), and Gloo (TCP/IP) derived from published empirical benchmarks.
3. Full Infrastructure Simulation: A simulated environment built using Terraform and a Kubernetes operator.
4. Resource-Monitoring Layer: System tracking implemented via psutil and an eBPF-style packet tracer to measure latency, CPU, memory, and tail-latency differences.
5. Reproducible Artefact Suite: A complete set of outputs from a controlled, seeded 50-iteration synthetic FSDP-style experiment, including CSV timelines, JSON reports, and ten Matplotlib visualisations.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Research Context](#12-objective-and-research-context)
  - [1.3 Contributions](#13-contributions)
- [2. Foundations and Related Work](#2-foundations-and-related-work)
  - [2.1 NCCL — NVIDIA Collective Communications Library](#21-nccl--nvidia-collective-communications-library)
  - [2.2 XDP — eXpress Data Path](#22-xdp--express-data-path)
  - [2.3 Gloo — Facebook's Collective Communication Library](#23-gloo--facebooks-collective-communication-library)
- [3. Methodology](#3-methodology)
  - [3.1 System Context](#31-system-context)
  - [3.2 System Overview](#32-system-overview)
  - [3.3 Simulation Pipeline](#33-simulation-pipeline)
  - [3.4 How the Project Runs Experiments](#34-how-the-project-runs-experiments)
- [4. Evaluation](#4-evaluation)
  - [4.1 Primary Metrics](#41-primary-metrics)
  - [4.2 Secondary Metrics (Plot-Only)](#42-secondary-metrics-plot-only)
- [5. Results](#5-results)
  - [5.1 Latency Analysis](#51-latency-analysis)
  - [5.2 The Three Latency Tiers](#52-the-three-latency-tiers)
  - [5.3 Resource Interpretation](#53-resource-interpretation)
  - [5.4 Tail Latency Analysis](#54-tail-latency-analysis)
  - [5.5 The Trade-off Plot Interpretation](#55-the-trade-off-plot-interpretation)
  - [5.6 eBPF Monitoring Results](#56-ebpf-monitoring-results)
- [6. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#6-repository-structure-installation-usage-configuration-and-reproducibility)
  - [6.1 Repository Structure](#61-repository-structure)
  - [6.2 Prerequisites](#62-prerequisites)
  - [6.3 Step-by-Step Reproducibility Guide (Steps 1–10)](#63-step-by-step-reproducibility-guide-steps-110)
  - [6.4 Configuration](#64-configuration)
  - [6.5 Reproducibility](#65-reproducibility)
- [7. Conclusion](#7-conclusion)
- [8. Ethics and Intended Use](#8-ethics-and-intended-use)
- [9. References](#9-references)
- [10. License](#10-license)
- [About](#about)

---

## 1. Introduction

This project is a deterministic, systems-level simulator for evaluating collective communication backends used in multi-node Large Language Model (LLM) training and inference. It does not run actual LLM training such as PyTorch DeepSpeed or HuggingFace, nor does it use real GPUs or send real network packets. Instead, it models the performance of three communication libraries:

- **NCCL** — NVIDIA Collective Communications Library — uses RDMA/InfiniBand for GPU-to-GPU direct memory access.
- **XDP** — eXpress Data Path — uses AF_XDP kernel-bypass sockets for CPU-mediated network communication.
- **Gloo** — uses standard TCP/IP sockets, CPU-bound and without special hardware.

### 1.1 Motivation

Deploying actual multi-node GPU clusters to benchmark NCCL versus XDP versus Gloo is prohibitively expensive — thousands of dollars per hour — difficult to reproduce due to network jitter and thermal throttling, and limited by hardware availability. This project solves those problems by using mathematical latency models derived from published empirical benchmarks, by simulating infrastructure with Terraform and Kubernetes to demonstrate real-world deployment pipelines, and by measuring the real CPU and memory usage of the simulation itself with psutil. No actual LLMs are loaded. The project simulates the communication patterns typical of LLMs during distributed training: a model size of 1000 MB representing an approximately 0.6B-parameter model's weights; a gradient size of 256 MB, the size of gradients exchanged during backpropagation; and four collectives — AllReduce, AllGather, ReduceScatter and Broadcast — the operations that dominate distributed training communication.

### 1.2 Objective and Research Context

The objective is to systematically characterise the performance tiers of three collective-communication backends — data-center RDMA (NCCL), kernel-bypass host network (XDP), and standard Ethernet TCP (Gloo) — under a fixed synthetic FSDP-style workload. The simulator measures total and per-iteration communication time, per-collective latency, percentiles, speedups between backends, real CPU and memory usage, and eBPF-style per-packet latency and drop rates. The project also asks whether a seeded, deterministic simulator with a fixed alpha-beta latency model can make systems research on collective communication reproducible across independent runs.

### 1.3 Contributions

1. A four-stage simulation pipeline covering infrastructure, backend, workload, and resource monitoring.
2. An alpha-beta latency model calibrated against published empirical benchmarks for NCCL, XDP, and Gloo.
3. A full infrastructure simulation using Terraform for mock OCI resources and a Kubernetes operator simulator for NCCL job lifecycle.
4. A resource-monitoring layer using psutil for real CPU and RSS and an eBPF-style packet tracer, producing per-packet latency and drop-rate statistics.
5. A reproducible artefact suite: three CSV timelines, one JSON report, and ten Matplotlib visualisations.
6. An explicit ethics and dual-use statement for systems-level simulation research.

---

## 2. Foundations and Related Work

The project compares three networking and collective-communication technologies used by distributed machine-learning systems to make multiple GPUs or CPUs work together. NCCL is the data-center RDMA backend, XDP is a kernel-bypass packet-processing hook that can be used as a transport foundation, and Gloo is the standard TCP/IP collective backend. The simulator models each with an alpha-beta latency model calibrated against published benchmarks, so the comparison is grounded in documented performance tiers rather than in a new measurement of real hardware.

### 2.1 NCCL — NVIDIA Collective Communications Library
NCCL is NVIDIA's library for multi-GPU and multi-node collective communication. It is used by PyTorch's distributed module, TensorFlow's single-host multi-GPU mirrored distribution strategy, and most modern LLM training frameworks such as DeepSpeed, Megatron-LM, and Fully Sharded Data Parallel (FSDP). First released in 2016 and written in C++ with CUDA, it is open source and widely adopted across PyTorch, TensorFlow, JAX, DeepSpeed, Megatron, and vLLM.

When training a model on 8 GPUs across 2 nodes, the GPUs must synchronise gradients and parameters thousands of times per second. Doing this inefficiently would severely degrade training throughput. NCCL provides highly optimised collective operations—including all-reduce, all-gather, reduce-scatter, and broadcast—that minimise both latency and bandwidth usage.

NCCL chooses its transport layer automatically based on the hardware. On the same node with NVLink-connected GPUs, it uses direct GPU-to-GPU memory transfers at roughly 600 GB/s per GPU. On the same node with GPUs on the same PCIe root, it uses peer-to-peer direct memory access at roughly 32 GB/s. Across nodes through Mellanox network interface cards, it uses InfiniBand or RDMA over Converged Ethernet (RoCE) at 100–400 Gbps with RDMA. With GPUDirect RDMA, the network card writes directly to GPU memory and bypasses the CPU. As a fallback, it uses TCP/IP at 10–100 Gbps over a standard network socket.

Key NCCL technologies include ring-based all-reduce for bandwidth-optimal transfers, where participating ranks pass data chunks around a virtual ring; tree-based all-reduce for latency-optimal transfers on small messages; NVLink SHARP (NVLS) on H100 systems with NVSwitch, where reduction operations are offloaded directly to the switch; and kernel fusion, where multiple collective operations are combined into a single GPU kernel launch to reduce overhead. NCCL is fast because RDMA enables zero-copy data transfer directly from GPU memory to the network card without CPU involvement; GPUDirect lets the network card write to GPU memory without staging through host RAM; modern NVSwitch hardware can perform reductions inside the switch fabric; and NCCL operations execute on a separate CUDA execution stream, overlapping communication with computation.

NCCL should be used for training on NVIDIA GPUs whenever possible, for inference with tensor parallelism (such as in vLLM or TensorRT-LLM), and for any multi-GPU collective operation. When NCCL is unavailable, AMD GPUs rely on RCCL, Intel GPUs use oneCCL, CPU-only training uses Gloo or MPI, and systems lacking InfiniBand hardware fall back to TCP, losing most of NCCL's performance advantage.

### 2.2 XDP — eXpress Data Path

XDP is a Linux kernel feature that lets extended Berkeley Packet Filter (eBPF) programs run inside the network device driver before a packet enters the kernel network stack. Rather than being a collective-communication library like NCCL or Gloo, it is a low-level packet-processing hook. Introduced in Linux 4.8 in 2016 by Brenden Blanco, Tom Herbert, and Alexei Starovoitov from PLUMgrid, Facebook, and Google, XDP programs are written in a restricted C dialect compiled to eBPF bytecode and exposed to user space through the address-family XDP socket interface. XDP is used by Cloudflare for DDoS mitigation, Facebook for the Katran load balancer, Cilium for Kubernetes networking, and Netflix for network observability.

Standard Linux network processing is slow because the network card receives a packet, the driver allocates a kernel socket buffer structure, the kernel processes the packet through multiple layers (including packet filtering, routing, and the TCP/IP stack), the payload is copied into a user-space buffer, and the application finally reads from that buffer. Each step consumes CPU cycles and requires memory copies. XDP bypasses the network-stack and user-copy steps entirely: the eBPF program executes at the driver level, zero-copy mode avoids socket-buffer allocation, the entire TCP/IP stack is bypassed, and user space reads packets from a ring buffer backed by pre-allocated zero-copy user memory.

Key XDP concepts include driver-level eBPF hooks, which attach to a specific network interface card to inspect every incoming packet before the kernel sees it; zero-copy user-space sockets, which allow applications to read packets directly from a ring buffer populated via direct memory access; shared user-space memory regions, where the network card writes incoming packets directly without copying; fast packet redirection, which lets an eBPF program forward packets directly to another network card, CPU, or XDP program without kernel intervention; and busy-polling, where user space continuously checks for incoming packets in a tight loop rather than waiting for hardware interrupts—achieving minimal latency at the cost of full CPU core utilisation.

XDP is used for DDoS mitigation, where Cloudflare drops malicious traffic before it reaches the application layer; for layer-4 load balancing, as seen in Facebook's Katran load balancer; for Kubernetes container networking interfaces, where Cilium accelerates pod-to-pod traffic; for high-frequency trading, where firms build custom packet pipelines for microsecond execution; and in academic systems research to prototype new network protocols.

XDP is not a full replacement for NCCL. While it provides fast packet input/output, it does not implement collective algorithms such as ring or tree all-reduce, lacks direct GPU memory access comparable to GPUDirect, and offers no RDMA semantics such as one-sided operations or zero-copy GPU reads. To build an XDP-based collective library, a developer would have to implement the collective algorithm manually, copy data from GPU memory to host memory, push it through the XDP ring buffer, receive it on the remote host, and copy it back into GPU memory—with each step adding latency. XDP is appropriate when custom line-rate packet processing is needed, when RDMA hardware is unavailable but kernel bypass is still desired, or when building custom research prototypes. It is not appropriate when NCCL is available, as NCCL outperforms it by a wide margin on GPUs.

### 2.3 Gloo — Facebook's Collective Communication Library

Gloo is a collective communication library developed by Facebook (Meta) in 2017 for CPU-based distributed training and as a fallback backend for PyTorch's distributed module. It runs over standard TCP/IP sockets and requires no specialised hardware. Written in C++ with Python bindings, it is open source and used as a CPU backend in PyTorch, Caffe2, Horovod, and fastai.

Not every distributed-training environment has InfiniBand or NVLink. Training often takes place on a laptop, a CPU-only server, a mixed cluster without RDMA, or a development machine with two GPUs lacking a high-speed interconnect. Gloo provides the same collective operations—such as all-reduce, all-gather, and broadcast—over standard TCP, allowing it to run on virtually any hardware.

Gloo is structured into two layers. Its transport layer uses standard operating system send and receive calls over TCP, an encrypted TLS-over-TCP variant for untrusted networks, and InfiniBand when available (though its InfiniBand path is less optimised than NCCL's). Its algorithm layer implements ring-based all-reduce, passing data chunks around a virtual ring just like NCCL; halving-doubling all-reduce as an alternative for small node counts; and tree-based broadcast dissemination.

Gloo's limitations stem from its CPU-mediated data path, where every packet traverses kernel system calls and consumes significant CPU resources. Because it lacks GPUDirect support, data must travel from GPU to host memory, through the network card, into remote host memory, and finally to the remote GPU. Furthermore, TCP congestion control introduces variable latency and retransmission delays on packet loss, packets are processed individually without hardware-level collective offloading, and calls are synchronous and blocking by default unless explicitly configured otherwise.

Gloo is used as PyTorch's default backend for CPU-only distributed training, as a fallback when part of a cluster lacks GPUs, for local debugging since it requires no specialised hardware, and for cross-platform development because it supports macOS, Linux, and Windows (whereas NCCL is Linux-only). Gloo should be chosen for CPU-only workloads, clusters without RDMA hardware, cross-platform testing, and as a fallback when NCCL fails to initialise. It should be avoided for multi-GPU training when NCCL is available—where Gloo is 5 to 15 times slower—as well as for production LLM training or latency-sensitive workloads where TCP jitter would severely bottleneck performance.

---

## 3. Methodology

### 3.1 System Context

#### Objective

Characterise the latency, CPU, memory, and tail-latency differences between NCCL, XDP, and Gloo under a fixed synthetic FSDP-style workload of 50 iterations with four collectives, using a seeded deterministic simulator with an alpha-beta latency model calibrated against published benchmarks.

#### System Boundary

The simulator covers infrastructure simulation through Terraform and a Kubernetes operator, backend simulation through alpha-beta models, workload simulation with four collectives per iteration, resource monitoring through psutil, eBPF-style packet tracing, and Matplotlib visualisation. It does **not** run real GPUs, real LLMs, real RDMA, real AF_XDP, or real TCP/IP traffic. Its outputs are model predictions, not empirical measurements.

### 3.2 System Overview

The repository implements a deterministic simulator with four stages, all executed locally or on a single VM without requiring GPUs or a cluster. First, infrastructure simulation uses Terraform to generate mock OCI resources — VCN, subnets, instances, and placement groups — with deterministic IPs seeded at 42, while a Kubernetes operator simulator models the lifecycle of a distributed NCCL training job with pods transitioning from Pending to Running to Succeeded across deterministic reconcile loops. Second, backend simulation models each backend with an alpha-beta latency model calibrated against published benchmarks, using different constants for NCCL, XDP, and Gloo. Third, workload simulation runs 50 iterations of a synthetic FSDP-style workload with four collectives — AllReduce, AllGather, ReduceScatter, and Broadcast — with jittered model and gradient sizes. Fourth, resource monitoring and visualisation capture real CPU time and RSS memory via psutil and produce ten Matplotlib plots summarising latency distributions, cumulative time, resource trade-offs, and speedups.

The three backends and their alpha-beta constants are given in Section 3.3. The full experimental data path is the simulator itself. The infrastructure simulation demonstrates a deployment pipeline but does not participate in the measurement data path.

### 3.3 Simulation Pipeline

The experimental pipeline has four stages.

**Stage 1 — Infrastructure simulation.** The Terraform simulator module generates mock OCI resources — VCN, subnets, instances, placement groups — and produces deterministic IPs seeded at 42, showing how the pipeline would look if deployed to Oracle Cloud. The Kubernetes operator simulator module simulates the lifecycle of a distributed NCCL training job, with pods transitioning from Pending to Running to Succeeded across deterministic reconcile loops.

**Stage 2 — Backend simulation.** Each backend uses the alpha-beta latency model:

```text
T_latency = α + β · log2(N) + S/B + γ · N · S + overhead
```

Here α is fixed startup latency in microseconds, β is the logarithmic scaling factor for message size, S is data size in MB, B is effective bandwidth in MB/s, γ is the per-rank congestion factor, and N is the total number of ranks. The three backends differ in these constants:

| Backend | Alpha (µs) | Beta | Gamma | Bandwidth | Network |
|---|---|---|---|---|---|
| NCCL | 15.0 | 0.8 | 0.02 | 100 Gbps | InfiniBand (RDMA) |
| XDP | 40.0 | 1.6 | 0.045 | 40 Gbps | 40 GbE plus eBPF overhead |
| Gloo | 120.0 | 3.5 | 0.150 | 10 Gbps | TCP/IP |

**Stage 3 — Workload simulation.** For each of the 50 iterations, the simulator applies random model-size jitter of ±5%, applies random gradient-size jitter of ±5%, executes four collectives — AllReduce, AllGather, ReduceScatter, and Broadcast — and records latency for each collective per rank.

**Stage 4 — Resource monitoring and visualisation.** The resource monitor module uses psutil to capture real CPU time and RSS memory consumed by the Python process during each backend simulation. Ten plots are generated via Matplotlib for latency distributions, cumulative time, resource trade-offs, speedups, and related visualisations.

### 3.4 How the Project Runs Experiments

The project **does not run any LLM**. It does not download Qwen, Llama, or any other model, does not do inference or training, and is not a real vLLM cluster. Instead, it uses a synthetic workload model that mimics what an LLM training iteration requires from the network. A single training iteration of a distributed LLM sends four collectives in order: AllReduce of the gradient with size equal to the gradient-size parameter, 256 MB by default; AllGather of model parameters with size equal to the model-size parameter divided by the GPUs-per-node setting, 1000/4 = 250 MB; ReduceScatter of the gradient with size 256 MB; and Broadcast of model parameters with size equal to the model-size parameter divided by the total-rank count, 1000/8 = 125 MB. This pattern is exactly what FSDP does per step, so the simulation predicts what the network cost would be if FSDP ran on this cluster.

For the first AllReduce in the first iteration, the calculation can be shown as follows.

### Starting inputs

| Input | What it means | Starting value |
|---|---|---|
| Data size | The amount of gradient data sent in this AllReduce, with a small random ±5% variation. | `256 MB × 1.045 = 267.5 MB` |
| Rank count | The number of GPU workers participating: 2 nodes with 4 GPUs each. | `2 × 4 = 8 ranks` |
| NCCL settings | The fixed latency constants used by the NCCL model. | Startup cost `α = 15.0`, size scaling `β = 0.8`, congestion factor `γ = 0.02`, bandwidth `BW = 100 Gbps` |

### NCCL calculation

| Step | What we are computing | Calculation | Result |
|---|---|---|---|
| 1 | Effective bandwidth | Start with 100 Gbps shared across 8 ranks. Then subtract a size-dependent overhead of about 7.65%. | `11,543 MB/s` |
| 2 | Base latency | Add four costs: fixed startup, size-scaling cost, data-transfer cost, and congestion cost. | `60.67 µs` |
| 3 | Jittered latency | Apply a seeded random variation of about ±5%: `60.67 × N(1.0, 0.05)`. | `≈ 62.6 µs` |

This matches the recorded value `0.0626 ms` in the NCCL timeline CSV.

### Backend comparison for the same AllReduce

| Backend | Startup cost α | Size scaling β | Congestion factor γ | Extra overhead | Approximate latency |
|---|---:|---:|---:|---|---|
| Gloo | `120` | `3.5` | `0.15` | None | `≈ 550 µs = 0.55 ms` |
| XDP | `40` | `1.6` | `0.045` | eBPF overhead of approximately `130 packets × 1.5 ns` | `≈ 370 µs = 0.37 ms` |

By running 50 iterations × 4 collectives × 3 repeats = 600 latency draws per backend, then emitting only one event per collective per iteration, the CSV contains 200 events per backend, because 50×4 = 200. Each row is one collective operation. The realistic LLM-training workflow uses gradient and model sizes chosen to match a 1B-parameter model trained with FSDP — 1000 MB full model and 256 MB per-gradient shard — and 8 ranks, equal to 2 nodes × 4 GPUs, matching a small A10G cluster.

---

## 4. Evaluation

### 4.1 Primary Metrics

- **Total communication time**: Computed in the total-time field of the trace as the sum of all 200 event latencies, measuring the overall network cost of training.
- **Average per-iteration time**: Computed in the average-iteration-time field of the trace by dividing total communication time by the total number of iterations, showing the time added to each training step.
- **p50, p95, and p99 latency**: Computed per backend as the 50th, 95th, and 99th percentiles of per-collective latency to capture tail-latency sensitivity.
- **Speedup of NCCL vs. Gloo**: Computed during cross-backend comparison as the ratio of Gloo execution time to NCCL execution time, quantifying the magnitude of the RDMA advantage.
- **Speedup of XDP vs. Gloo**: Computed during cross-backend comparison as the ratio of Gloo execution time to XDP execution time, quantifying the kernel-bypass advantage.
- **Speedup of NCCL vs. XDP**: Computed during cross-backend comparison as the ratio of XDP execution time to NCCL execution time, measuring the performance gap between RDMA and kernel bypass.
- **CPU usage (%)**: Computed by the resource monitor as actual CPU time divided by wall-clock time to evaluate the processing overhead of each backend.
- **Resident Set Size (RSS) memory (MB)**: Computed by the resource monitor as the actual process memory footprint after block execution to track memory consumption per backend.
- **eBPF p95 and p99 latency**: Computed by the eBPF simulator using kernel-level tracing percentiles to reveal network-level tail behaviour.
- **Packet drop rate**: Computed by the eBPF simulator as the number of dropped packets divided by total packets, serving as an indicator of network congestion.

### 4.2 Secondary Metrics (Plot-Only)

- **Per-collective mean** — which collective, AllReduce, AllGather, and so on, dominates time.
- **Cumulative time curve** — how total time scales over 50 iterations.
- **Per-rank timeline** — when each rank is active, i.e., rank utilisation.
- **Latency histogram** — distribution shape, bimodal for XDP due to eBPF overhead.
- **Trade-off scatter** — total time versus CPU usage for each backend.

---

## 5. Results

### 5.1 Latency Analysis

| Observation | Interpretation |
|---|---|
| NCCL is **8.58×** faster than Gloo | RDMA eliminates kernel copies. Every collective in NCCL costs roughly 10× less than Gloo. On a real cluster this is often 5–15×. |
| XDP is **1.44×** faster than Gloo | Kernel-bypass helps, but not as much as RDMA. XDP still has to copy to and from user-space UMEM and run eBPF per packet. |
| NCCL is **5.96×** faster than XDP | RDMA uses GPU-Direct: the NIC writes directly to GPU memory. XDP writes to host memory first, then copies to GPU. |

### 5.2 The Three Latency Tiers

From the per-collective mean plot, NCCL is approximately 0.05–0.06 ms per collective, the “data-center RDMA” tier; XDP is approximately 0.30–0.35 ms per collective, the “kernel-bypass host network” tier; and Gloo is approximately 0.40–0.50 ms per collective, the “standard Ethernet TCP” tier. These tiers match real-world benchmarks published by NVIDIA, MLCommons, and academic systems groups.

### 5.3 Resource Interpretation

| Backend | CPU (%) | Explanation |
|---|---|---|
| NCCL | 68.57 | RDMA offloads work — the Python thread mostly waits on the completion queue |
| XDP | 100.11 | Busy-poll on the AF_XDP ring; the core is pinned to >100% due to multi-threaded sampling |
| Gloo | 100.59 | TCP syscall per packet; kernel copy every hop |

For a large cluster, this CPU difference becomes critical: NCCL frees cores for compute, while Gloo bottlenecks on the CPU.

### 5.4 Tail Latency Analysis

From the latency distribution plot, NCCL has a tight distribution of 0.02–0.07 ms because RDMA is deterministic; XDP has a bimodal distribution with a low-latency peak near 0.30 ms and a high-latency peak near 0.35 ms due to occasional eBPF program misses; and Gloo is broad and noisy at 0.15–0.60 ms due to TCP retransmit and congestion-control variability.

### 5.5 The Trade-off Plot Interpretation

The scatter plot shows NCCL at (10 ms, 68%), the sweet spot of fast and CPU-light; XDP at (58 ms, 100%), medium speed and CPU-heavy; and Gloo at (84 ms, 100%), slow and CPU-heavy. The practical conclusion is that for real LLM training, NCCL is the only viable choice at scale. XDP is competitive only if RDMA hardware is unavailable. Gloo is a CPU-only fallback for debugging.

### 5.6 eBPF Monitoring Results

```text
Avg latency   : 21,339 µs (21.3 ms)
P95 latency   : 38,765 µs (38.8 ms)
P99 latency   : 40,318 µs (40.3 ms)
Packet drop   : 0.000%
```

These are **per-packet** latencies, much smaller than per-collective. They represent the transport-level view: how long an individual network packet takes to travel from source to destination. Zero drops means the simulated 100 Gbps link is not congested at this workload level.

---

## 6. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 6.1 Repository Structure

```text
high-throughput-llm-engine/
├── artifacts/                  # Simulation outputs (CSV + PNG + JSON)
├── configs/                    # Terraform IaC for OCI
│   ├── infrastructure.tf
│   ├── outputs.tf
│   ├── variables.tf
│   ├── user_data.sh.tpl
│   └── terraform.tfvars.example
├── scripts/
│   ├── clean_all.sh            # Remove venv, caches, artifacts, TF state
│   ├── setup.sh                # Silent install (prints "Setup complete.")
│   ├── run_all.sh              # Full experiment + summary
│   ├── run_simulation.py       # CLI entry point
│   └── display_results.py      # Formatted report viewer
├── simulation/
│   ├── __init__.py
│   ├── backends.py             # NCCL + XDP + Gloo classes
│   ├── ebpf_simulator.py       # bpfd packet tracing
│   ├── k8s_operator_simulator.py # NCCL job orchestration
│   ├── terraform_simulator.py  # Offline cluster provisioning
│   ├── resource_monitor.py     # Real psutil CPU/RSS
│   └── orchestrator.py         # Wires everything together + plots
├── tests/
│   └── test_simulation.py      # 5 pytest cases (determinism, ordering)
├── pyproject.toml
├── requirements.txt
├── conftest.py
└── README.md
```

### 6.2 Prerequisites

- **OS:** Ubuntu 22.04 or newer, tested on Oracle Cloud ARM and x86 instances.
- **Hardware:** Any CPU with 2 GB RAM; no GPU needed.
- **Software:** Python 3.10 or newer, git, wget, unzip.
- **Network:** Internet access for downloading Terraform and Python packages.

### 6.3 Step-by-Step Reproducibility Guide (Steps 1–10)

**Step 1 — Clone the repository.**

```bash
git clone <your-repo-url> high-throughput-llm-engine
cd high-throughput-llm-engine
```

**Step 2 — Full clean for a fresh start.**

```bash
chmod +x scripts/*.sh scripts/*.py
./scripts/clean_all.sh
```

The cleanup script removes the virtual environment, caches, artifacts, and Terraform state, and prints a completion line.

**Step 3 — Silent setup.**

```bash
./scripts/setup.sh
```

- The script silently installs system dependencies — build-essential, cmake, curl, unzip, git, wget, jq, and python3-venv — downloads Terraform 1.9.5, creates the Python virtual environment, installs Python packages with `pip install -r requirements.txt` and `pip install -e .`, and initialises Terraform inside `configs` with `terraform init -upgrade`.

**Step 4 — Run all experiments.**

```bash
./scripts/run_all.sh
```

- The script optionally validates Terraform silently and non-fatally, runs the simulation CLI entry point with 2 nodes, 4 GPUs per node, 50 iterations, and seed 42, runs pytest silently, and prints the formatted summary from the display-results script and lists the artifacts.
- The summary includes the node count, seed, Terraform cluster name, and backend comparison totals.

**Step 5 — Inspect the artifacts.**

```bash
ls -1 artifacts/
```

- The artifacts directory contains ten PNG plots — three CSV timelines named and the JSON report.

**Step 6 — View the JSON report.**

```bash
cat artifacts/simulation_report.json | python3 -m json.tool | head -50
```

**Step 7 — Manual re-run after setup.**

If only the simulation needs to be re-run and the virtual environment already exists:

```bash
source venv/bin/activate
python scripts/run_simulation.py \
    --nodes 2 --gpus-per-node 4 --iterations 50 \
    --output-dir artifacts --seed 42
python scripts/display_results.py artifacts/simulation_report.json
```

**Step 8 — Experiment with different parameters.**

```bash
# Larger cluster (4 nodes × 8 GPUs = 32 ranks)
python scripts/run_simulation.py --nodes 4 --gpus-per-node 8 --iterations 100 --seed 42

# Larger model (7B parameters ≈ 14 GB gradient)
python scripts/run_simulation.py --model-size 14000 --gradient-size 3500 --seed 42

# Different bandwidth
python scripts/run_simulation.py --bandwidth 200 --seed 42
```

**Step 9 — Real Terraform validation, optional and without credentials.**

```bash
cd configs
terraform validate
cd ..
```

The validation reports success when the configuration is valid.

**Step 10 — Full reset, nuclear clean.**

```bash
./scripts/clean_all.sh
sudo rm -rf venv
rm -rf configs/.terraform configs/terraform.tfstate* configs/tfplan
```

Then restart from Step 1.

### 6.4 Configuration

The README describes key configuration points rather than a separate config file. The simulation CLI accepts nodes, GPUs per node, iterations, output directory, seed, model size, gradient size, and bandwidth flags. Defaults are 2 nodes, 4 GPUs per node, 50 iterations, seed 42, model size 1000 MB, gradient size 256 MB, and 100 Gbps bandwidth for the NCCL reference. The `configs` directory holds the OCI infrastructure-as-code — `infrastructure.tf`, `outputs.tf`, `variables.tf`, `user_data.sh.tpl`, and an example Terraform variables file — and Terraform is validated with `terraform validate` and initialised with `terraform init -upgrade`. The Kubernetes operator simulator models the lifecycle of an NCCL job with pods transitioning from Pending to Running to Succeeded across deterministic reconcile loops. The eBPF simulator module produces per-packet latency and drop-rate statistics and is described as a `bpfd`-style tracer. The resource monitor uses psutil to capture real CPU time and RSS memory of the simulation itself. A single seed, 42, is passed through the simulation CLI and through the Terraform simulator so that every run produces identical numbers.

### 6.5 Reproducibility

The project is designed as a deterministic, seeded simulator. Running the same command with the same seed produces identical numbers on the same host and Python environment. Determinism is enforced through seeded generation in the workload simulation, the Terraform simulator, and the backends; through greedy or deterministic model choices in the backend constants; and through CPU-only unit tests. The artefact suite — three CSV timelines, one JSON report, and ten Matplotlib visualisations — is regenerated by the Step 4 command and is the primary reproducibility record. The README documents the exact commands for the full clean, silent setup, full experiment run, artefact inspection, JSON report inspection, manual re-run, parameter experiments, Terraform validation, and full reset.

---

## 7. Conclusion

- The project is a **simulator**, not a real distributed trainer. It does not use real GPUs or LLMs. It models the communication overhead of collective operations.
- **NCCL is the clear winner** because RDMA bypasses the CPU and kernel completely. This mirrors real-world results: InfiniBand NCCL is typically 8–15× faster than TCP-based Gloo.
- **XDP is a middle ground** but is still CPU-bound because it requires eBPF program execution at the driver level.
- **Resource usage** shows that faster communication uses less CPU — NCCL 68.57% versus Gloo 100.59% — confirming that CPU offload is a key benefit of RDMA.
- **Determinism**, with seed 42, ensures every run produces identical numbers, which is critical for reproducible research.
- This project demonstrates **systems-level thinking**: profiling memory hierarchies, network serialisation, and resource trade-offs — the exact skills valued in European CS PhD programs in systems, OS and architecture labs, and in AI infrastructure engineering roles.

---

## 8. Ethics and Intended Use

This repository is intended **strictly for systems research, education, and reproducible performance modelling**: to characterise the latency, CPU, and tail-latency differences between collective communication backends without requiring specialised hardware. The techniques and models are documented patterns already present in the public literature — NCCL, Gloo, XDP, SwitchML, ALEPH.

**Do not** deploy these techniques against:

- production training clusters without change control;
- networks you do not own or administer;
- any context where the simulated results would be presented as empirical measurements of real hardware.

The simulator is a **model**, not a measurement tool. Its outputs are predictions calibrated against published benchmarks. Users should not cite its numbers as if they were measured on real InfiniBand, real AF_XDP, or real TCP/IP paths.

If you use this code, please cite the underlying research — NCCL, Gloo, XDP, SwitchML, ALEPH — and note that the latency-minimisation objective is a proxy for system efficiency, **not** a goal in itself.

---

## 9. References

1. NVIDIA (2016–2024). *NCCL: NVIDIA Collective Communications Library.* NVIDIA Developer Documentation. https://developer.nvidia.com/nccl
2. Facebook (2017). *Gloo: Collective Communications Library.* GitHub. https://github.com/facebookincubator/gloo
3. Høiland-Jørgensen, T., et al. (2018). *The eXpress Data Path: Fast Programmable Packet Processing in the Operating System Kernel.* CoNEXT.
4. Gregg, B. (2019). *BPF Performance Tools.* Addison-Wesley.
5. Vieira, M. A. M., et al. (2020). *Fast Packet Processing with eBPF and XDP: Concepts, Code, Challenges, and Applications.* ACM Computing Surveys.
6. Sapio, A., et al. (2021). *SwitchML: Scaling Distributed Machine Learning to Millions of Parameters with In-Network Aggregation.* NSDI.
7. Li, S., et al. (2023). *ALEPH: Accelerating Distributed Training with eBPF-Based In-Network Aggregation.* SIGCOMM.
8. Sergeev, A., & Del Balso, M. (2018). *Horovod: Fast and Easy Distributed Deep Learning in TensorFlow.* arXiv:1802.05799.
9. Zhao, Y., et al. (2019). *PyTorch Distributed: Experiences on Accelerating Data Parallel Training.* VLDB.
10. Rajbhandari, S., et al. (2020). *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC20.
11. Ren, J., et al. (2021). *ZeRO-Offload: Democratizing Billion-Scale Model Training.* USENIX ATC.
12. Firestone, D., et al. (2018). *Azure Accelerated Networking: SmartNICs in the Public Cloud.* NSDI.
13. Foundation, T. L. (2020). *BPF and XDP Reference Guide.* Cilium Documentation.
14. HashiCorp (2024). *Terraform Documentation.* https://www.terraform.io/docs
15. Kubernetes Authors (2024). *Kubernetes Documentation.* https://kubernetes.io/docs
16. MLCommons (2024). *MLPerf Training Benchmark.* https://mlcommons.org/en/training-normal-1/
17. Hoefler, T., et al. (2010). *The International Exascale Software Project Roadmap.* IJHPCA.

Additional resources referenced by the original project:

- psutil for real CPU and RSS monitoring.
- Matplotlib for visualisation of latency distributions and trade-off plots.
- pytest for deterministic unit tests.
- Oracle Cloud Infrastructure (OCI) for the simulated Terraform deployment target.

---

## 10. License

MIT.

Provided for academic and systems research use. See `LICENSE` for the full text. Redistribution of the simulation models outside a research context is discouraged; if you fork this repository, preserve the [§8 Ethics and Intended Use](#8-ethics-and-intended-use) section verbatim.

---

## About

This repository is maintained as a reproducible systems research artefact. It is intended to support performance engineering studies of collective communication, backend comparison for distributed LLM training and inference, and reproducible measurement methodology for systems research. The framework is designed to be modular, portable across commodity Linux hosts, and reusable across production training stacks. It demonstrates systems-level thinking — profiling memory hierarchies, network serialisation, and resource trade-offs — with direct applicability to systems, OS and architecture research and to AI infrastructure engineering.
