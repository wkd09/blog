---
title: "04 GPU 하드웨어 계층 구조: 블록과 공유 메모리"
date: 2026-12-01 00:00:00 +0900
summary: "CUDA 스레드가 블록으로 묶이는 이유와 블록 동기화, 공유 메모리의 재사용, CPU와 GPU 사이의 데이터 이동을 살펴본다."
categories:
  - study
tags:
  - GPU
  - CUDA
  - Shared Memory
  - Synchronization
  - Computer Architecture
---

GPU에서 수많은 스레드가 같은 계산을 나눠 한다면, 서로의 결과가 필요할 때는 어떻게 기다릴까? CUDA는 스레드를 **블록(block)**으로 묶고, 같은 블록 안에서 데이터를 공유하고 동기화할 수 있게 한다. 블록이 하드웨어에 배치되는 방식부터 살펴보면 동기화 범위와 메모리 사용법을 함께 이해할 수 있다. [이전 글 · 03 GPU 실행 모델과 점유율]({{ site.baseurl }}{% post_url 2026-11-24-gpu-warps-and-occupancy %})

## 스레드, 블록, SM은 어떻게 다를까?

CUDA 커널을 실행할 때 프로그래머는 블록의 크기와 블록의 개수를 정한다. 여러 스레드가 한 블록을 이루고, 여러 블록이 하나의 **그리드(grid)**를 이룬다. 예를 들어 블록당 스레드 256개, 블록 100개로 실행하면 총 25,600개의 스레드가 작업을 나눠 맡는다.

![CUDA 커널의 그리드가 여러 블록으로 나뉘고 각 블록에 스레드가 들어가는 구조](https://developer.nvidia.com/blog/wp-content/uploads/2020/06/gpus-in-blocks-625x203.png)

그림 출처: [NVIDIA · CUDA Refresher, 그림 2](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)

블록은 프로그래밍 모델에서 정하는 작업 단위이고, **SM(Streaming Multiprocessor)**은 GPU 안에서 실제 명령을 실행하는 하드웨어다. 블록 하나는 실행되는 동안 한 SM에 배치되며, SM 하나에는 자원이 허용하는 만큼 여러 블록이 상주할 수 있다. 그리드의 블록이 모두 동시에 실행되는 것은 아니다. 먼저 배치된 블록이 끝나 자리가 나면 나머지 블록을 실행할 수 있다.

![커널의 블록들이 GPU의 여러 SM에 배치되는 예시](https://developer.nvidia.com/blog/wp-content/uploads/2020/06/kernel-execution-on-gpu-1-625x438.png)

그림 출처: [NVIDIA · CUDA Refresher, 그림 3](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)

블록은 협력의 단위다. 같은 블록의 스레드는 공유 메모리를 사용하고 블록 단위 장벽에서 서로 기다릴 수 있다. 실행 명령을 발행하는 단위는 블록과 구별해야 한다. NVIDIA GPU는 블록 안의 스레드를 보통 32개씩 **워프(warp)**로 묶고, SM의 워프 스케줄러가 실행할 준비가 된 워프를 선택한다. 스레드마다 별도의 스케줄러가 하나씩 필요한 구조는 아니다. [CUDA Programming Guide · Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

## 모든 블록이 서로 기다리면 무슨 일이 생길까?

SM에 동시에 상주할 수 있는 블록이 4개인데 그리드에는 8개가 있다고 하자. 먼저 실행된 블록 4개가 나머지 블록이 도착할 때까지 바쁜 대기 상태로 멈춘다면, 뒤의 4개는 SM에 배치될 자리를 얻지 못할 수 있다. 앞의 블록은 뒤의 블록을 기다리고, 뒤의 블록은 앞의 블록이 자원을 놓기를 기다리는 **교착 상태**다.

그래서 일반적인 커널에서 블록 사이에 직접 만든 그리드 전체 장벽을 가정하면 안 된다. 보통은 첫 커널이 끝난 뒤 같은 스트림에서 다음 커널을 실행해 단계 사이를 나눈다. 다만 그리드 동기화가 원천적으로 불가능한 것은 아니다. CUDA **Cooperative Groups**는 지원 장치에서 협력 커널을 정해진 제약에 맞게 실행할 때 그리드 전체 동기화를 제공한다. 지원 하드웨어의 블록 클러스터에서도 클러스터 범위의 협력이 가능하다. [CUDA Programming Guide · Cooperative Groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html) · [Thread Block Clusters](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#thread-block-clusters)

GPU가 다른 작업을 위해 블록을 중단할 수 있는 경우도 있지만, 일반적인 커널에서 이런 동작이 직접 만든 장벽의 진행을 보장한다고 가정할 수 없다. 반면 이미 SM에 상주한 워프 사이의 전환은 각 워프의 상태를 유지한 채 진행할 수 있어 메모리 대기 시간을 숨기는 데 쓰인다. [CUDA Best Practices Guide · Threading](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#differences-between-host-and-device)

## 공유 메모리는 왜 쓸까?

GPU의 글로벌 메모리는 큰 데이터를 보관하지만, 접근 지연이 있고 대역폭도 한정되어 있다. **공유 메모리(shared memory)**는 SM에 있는 작은 온칩 메모리다. 블록 안의 스레드가 함께 접근할 수 있고, 프로그래머가 무엇을 넣고 언제 재사용할지 직접 정한다. 같은 SM에 상주하는 블록들은 물리적 공유 메모리 자원을 나눠 쓰지만, 일반적인 공유 메모리의 데이터는 블록마다 분리된다.

![GPU의 SM 내부 레지스터와 공유 메모리, SM들이 공유하는 L2 캐시와 글로벌 메모리의 관계](https://developer.nvidia.com/blog/wp-content/uploads/2020/06/memory-hierarchy-in-gpus-1-625x381.png)

그림 출처: [NVIDIA · CUDA Refresher, 그림 4](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)

하드웨어 캐시가 접근한 데이터를 자동으로 보관하는 것과 달리, 공유 메모리는 커널이 명시적으로 관리한다. 글로벌 메모리 접근도 캐시에 적중할 수 있고, 공유 메모리의 성능은 접근 패턴과 뱅크 충돌에 영향을 받는다. 따라서 공유 메모리가 항상 일정한 배수로 빠르다고 말할 수는 없다. [CUDA Best Practices Guide · Shared Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-and-memory-banks)

### 한 번 읽고 여러 번 사용하기

행렬 곱에서 여러 스레드가 같은 입력 조각을 사용한다고 하자. 그 조각을 **타일(tile)**로 나눠 다음처럼 처리할 수 있다.

1. 블록의 스레드들이 협력해 글로벌 메모리의 타일을 공유 메모리로 가져온다.
2. 필요한 쓰기가 끝나도록 블록의 스레드를 동기화한다.
3. 각 스레드가 공유 메모리의 값을 재사용해 자신의 결과를 계산한다.
4. 다음 타일로 덮어쓰기 전에, 현재 타일을 읽는 스레드들이 작업을 마쳤는지 동기화한다.

두 번째 단계가 없으면 어떤 스레드는 다른 스레드가 데이터를 쓰기 전에 값을 읽을 수 있다. 네 번째 단계가 없으면 다른 스레드가 아직 읽는 값을 먼저 덮어쓸 수 있다. 스레드 간 의존 관계가 같은 워프에만 한정된다면 더 좁은 범위의 동기화로 충분한 경우도 있다. [CUDA Best Practices Guide · Shared Memory in Matrix Multiplication](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#shared-memory-in-matrix-multiplication-c-ab)

### 공유 메모리를 많이 쓰면 항상 좋을까?

공유 메모리는 빠르지만 SM마다 용량이 제한되어 있다. 블록 하나가 더 많이 차지하면 같은 SM에 동시에 상주할 수 있는 블록과 워프가 줄어들 수 있다. 대기 중인 워프 대신 실행할 준비가 된 워프가 부족해지면 처리량도 떨어질 수 있다. 타일을 크게 만들어 재사용을 늘리는 이점과 상주 워프가 줄어드는 비용을 실제 커널 실행 시간으로 비교해야 한다. [CUDA Best Practices Guide · Occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#occupancy)

## CPU RAM과 GPU 메모리 사이의 거리

별도 GPU를 사용하는 일반적인 시스템에서는 CPU의 시스템 RAM과 GPU의 장치 메모리가 물리적으로 분리되어 있다. CPU와 GPU 사이의 연결을 통한 데이터 이동은 GPU의 장치 메모리 내부 접근과 다른 비용을 가진다. 다만 통합 GPU처럼 CPU와 GPU가 물리적 메모리를 공유하는 시스템도 있으므로 모든 GPU가 PCIe로 별도 메모리에 연결된 것은 아니다. [CUDA Best Practices Guide · Heterogeneous Computing](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#heterogeneous-computing)

예를 들어 GPU 계산이 1ms이고 입력과 출력 전송이 합쳐 100ms라면, 전송과 계산을 순서대로 수행할 때 총 시간은 약 101ms다. CPU에서 같은 작업을 전송 없이 20ms에 끝낸다면 이 예에서는 CPU가 더 빠르다. 숫자는 설명을 위한 가정이며 실제 시간은 장치, 데이터 크기와 구현에 따라 다르다.

전송 비용을 줄이거나 숨기는 방법은 다음과 같다.

- **GPU에 데이터를 유지하고 재사용한다.** 여러 커널이 같은 데이터를 쓴다면 매번 CPU로 중간 결과를 복사하지 않는다.
- **전송과 계산을 겹친다.** 지원 장치에서 데이터를 여러 청크로 나누고 비동기 복사와 별도 스트림을 사용하면, 한 청크를 계산하는 동안 다른 청크를 전송할 수 있다. 호스트 메모리의 페이지 고정 등 필요한 조건을 확인해야 한다.
- **Unified Memory의 데이터 이동을 살핀다.** 통합된 주소 공간은 프로그래밍을 편하게 하지만, 물리적으로 분리된 메모리 사이에서 페이지 이동이나 원격 접근에 따른 비용이 사라지는 것은 아니다. 동작은 시스템의 하드웨어와 메모리 지원에 따라 달라진다.

[CUDA Best Practices Guide · Data Transfer](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#data-transfer-between-host-and-device) · [CUDA Programming Guide · Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)

블록 내부에서는 공유 메모리에 가져온 데이터를 안전하게 재사용하고, 장치 바깥에서는 CPU와 GPU 사이에 옮기는 양을 줄인다. 두 경우 모두 데이터를 사용하는 위치와 이동 비용을 함께 살펴보는 것이 핵심이다.
