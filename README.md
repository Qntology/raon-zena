# RAON ZENA

**KRAFTON Raon Zena(크래프톤 라온 제나)** 는 게임 화면을 실시간으로 보고 시선·표정·짧은 코칭 대사로 반응하는 인게임 AI 버튜버 컴패니언입니다. 이 저장소는 Master PRD v3.0을 바탕으로 만든 Rust 워크스페이스입니다.

> 상태: **기반 구현 단계**입니다. 다음은 실제 가중치나 테스트로 검증했습니다.
> - 양자화기: 원본 KRAFTON 가중치를 실제로 양자화했습니다.
> - **Raon-1-nano 추론 엔진(candle)**: 공식 PyTorch 구현과 로짓이 일치(KL 2.6e-11, top-1 100%)하고, 실제 모델이 Zena 툴콜을 생성합니다.
> - LLM 가속은 `logis-center`와 같은 `candle-rocm-vulkan` 포크로 붙였습니다(CUDA / ROCm / Vulkan / Metal). 단, 처음 개발한 환경에는 GPU가 없어 GPU 실행 속도는 측정하지 못했습니다(아래 Windows 클라이언트 항목 참고).
> - 이벤트 센서, NLP-NMS 라우터, 툴콜·아바타 매핑
> - **단어 사전 기반 캐릭터 표현**: logis-center `bias.json` 형식의 표현 사전으로 사용자의 말과 PC 화면을 같은 표현 도메인으로 잡아내고, 사전에 적힌 표정·동작·대사로 반응합니다(LLM 없이). 사전은 **LanceDB**에 있으며 실행 중에 고치거나 사용 중에 배우고, 되돌릴 수도 있습니다.
> - **주기적 화면 감지(Raon-VisionEncoder, candle)**: 공식 PyTorch 출력과 코사인 1.000000 일치. noto-sandbox의 체커·fovea·지뢰찾기 패스를 이식했고, 프레임은 저장하지 않습니다. LLM은 필요할 때만 올립니다. [`docs/EXPRESSION.md`](docs/EXPRESSION.md)
> - Windows 클라이언트: RTX 3050 Laptop + Windows 11에서 실제 오버레이 창을 띄워 스크립트 대화(사전 반응, 트랙 전환, 액세서리, 스트리밍 코칭, 작별 후 종료)를 확인했습니다. `--snapshot`으로 3패스 렌더 결과를 PNG로 확인했습니다. 이 머신에서 `--features cuda` 빌드와 GPU 커널(밀집·Q8_0 matmul)이 CPU 결과와 일치하는 것을 확인했습니다. 단, 가중치가 없어 Raon-1-nano의 GPU 생성 속도는 아직 측정하지 못했습니다.
> - **5대 과업 반영(2026-11-17)**: premium-discount 공유 라이브러리 링크, 아바타 카탈로그(고정 URL · SHA-256, 3D 기본 VRM 자동 내려받기)와 MToon-lite 셰이더 보정, `google/siglip2-so400m-patch16-naflex` 로더(transformers 참조와 이미지 코사인 1.000000 · 텍스트 0.999999). [`docs/MASTER_PLAN_5.md`](docs/MASTER_PLAN_5.md)
> - **캐릭터 챗·전용 이모티콘·투트랙 헤드리스 MCP**: 멀티턴 기억, 스트리밍 툴콜(표정 선행), 능동적 말걸기, 말풍선·채팅창, 14종 캐릭터 전용 이모티콘(SD 스탬프, 3D 프롭, 만화 표정), SolidCraft/서브컬처 MCP 에셋 파이프라인. [`docs/CHARACTER.md`](docs/CHARACTER.md)
>
> - **컴패니언 고도화(2026-11-21 ~ 12-09)**: 최종 개선안(브리프 · 코칭 게이트 · 참조 해소 · 5분 노출 장부 · 입력 PII 가드), PD 공리 A1–A5 / 명제 T1–T4 반영(프라이버시 상태기계 · UIA · RAG · 표면 전환), 선택 책(choice book) · 구역 금고(zone vault) 연동, 퇴장 후 코스 요약 사이드카, louis-vision `lv-sds` · `lv-avatar` 로 캐릭터/아바타 파이프라인 통합. 자세한 내용은 [최근 변경](#최근-변경-2026-11-21--12-09)과 [저장소 간 관계 · 핀](#저장소-간-관계--핀)을 보세요.
>
> TTS는 아직 스텁입니다. 자세한 내용은 [현재 범위와 한계](#현재-범위와-한계)를 보세요.

## 구성

| 경로 | PRD 단계 | 내용 |
|---|---|---|
| `crates/zena-core` | §2.1 · §2.4 · §4 · §5 | 화면 중앙 기준 극좌표 `(r, θ)` 변환과 Inward/Outward 흐름 판정, Lv1–Lv3 반응 라우팅, 툴콜 스키마와 Raon 네이티브 `<tool_call>` 파서(스트리밍 증분 파싱 `stream`), Live2D/VRM 파라미터 매핑(louis-vision `lv_avatar::puppet` 어댑터, 한글 중성 기반 비셈 립싱크), Win32 스타일 계산(`window`), 안전 종료 시퀀스, FPS 스로틀. 컴패니언 모듈: `brief`(요청별 코칭 슬롯) · `claims` / `reference` / `hydrate`(평가 기록 기반 프롬프트 재료, 짧은 질문의 참조 해소, 검색 히트 라벨) · `coach`(방해하지 않는 선제 마찰 코칭) · `exposure`(5분 노출 장부) · `ingress_guard`(입력 · 음성 · 드롭 텍스트의 PII 앞문) · `loop_route`(상황 라우팅 · L0 표면 전환 계획) · `nav_target`(다른 앱 창의 번호 대상 가리키기) · `session` · `cues`(Lv2 사전 캐시 큐) · `prompt`(ChatML 빌더). 계약은 premium-discount `contracts/` 의 `contextual_rag_v1` · `privacy_shield_v1` · `proactive_friction_v1` · `course_nav_v1` 등을 따릅니다 |
| (louis-vision) `lv-screen` | §2.1 · §2.2 | 로그 휘도 차분 WGSL 셰이더와 CPU 참조, ROI 추적, 화면 극좌표(`zena_core::geometry` 가 다시 내보냄), NaFlex 패치, 화면 종류 `VisionKind`(`zena_lexicon` 이 다시 내보냄). 예전 `crates/zena-sensor` (2026-11-17 premium-discount `premium-discount-sensor` 로 옮겼고, 이후 louis-vision Tier 1 `lv-screen` 으로 통합) |
| `crates/nlp-nms-router` | §2.3 | 제나의 라우터: 단어 사전(`zena-lexicon`)을 도메인 은행으로(항목 내용 = 제나의 `Action`), 호출어("제나야" …), 시스템 명령 · 사전 표현 · Lv3 질의 · 시선 대상. 도메인 중립 코어(조사 박리, 역할 · 부정 분석, 해시 · granite 임베딩, 제네릭 도메인 은행, 구간 · 시간 의미 · 공간-글 NMS)는 premium-discount `premium-discount-nms` 이고 예전 모듈 경로로 다시 내보냅니다 (2026-11-17 premium-discount 로 옮김). 라우터는 `syntactic_spans`, 홀수 부정 · 양보절 보류, 지연 span 벡터 중복 제거를 연결했습니다 (2026-12-04). [`docs/plans/relative-value-sds.md`](docs/plans/relative-value-sds.md) §11 |
| `crates/raon-quant` | §3 | Raon 모델의 **4계층 피라미드 계획**(Raon-1-nano · Raon-VisionEncoder · google SigLIP2)과 Raon-1-nano 블록 캐시, `raon-quant` 명령. 형식(safetensors · GGUF · imatrix) · K-quant 인코더 · 융합 커널 · 어휘 잘라 내기(`vocab` · 언어 규칙 `trim` · `lmhead` ColdGuard)는 premium-discount `premium-discount-quant` 이고 예전 경로로 다시 내보냅니다 (2026-11-17 premium-discount 로 옮김) |
| `crates/zena-lexicon` | §2.3 · §4 | **표현 사전**: logis-center `bias.json` 노드 형식(`semantic`/`bias`/`prejudice`/`exact_match`)에 `express`(표정·동작·대사), `command`, `ask`, noto식 `vision` 노드를 더한 `data/zena_lexicon.json`. 기능 `lancedb`로 **LanceDB 저장소**(공식 Rust SDK): 리비전, 핫 리로드, n-gram BM25, 1152-d 앵커 벡터 검색, 학습 후보, Lance 타임트래블 롤백 |
| (premium-discount) `premium-discount-nlp` | NLP-NMS v2 | Stanza(ONNX, 12개 언어)와 granite-embedding-97m-multilingual-r2. 예전 `crates/zena-nlp` (2026-11-17 premium-discount 로 옮김). 모델은 `PD_*` · `RAON_*` 환경 변수, `%LOCALAPPDATA%\premium.discount` · `RaonZena` · `logis-center` 의 `models` 순서로 찾습니다 |
| `crates/zena-sds` | NLP-NMS v2 | logis-center **Score Dynamics** 이식: 스코프 백오프 적응 기준선(Welford + 최근 링), 감쇠 형상, 혼동 사전, 전이 사전 확률, 이중 센터링과 적응 배타 배정, 원장 + 실행별 run 파일 코드는 premium-discount `premium-discount-sds` 로 옮겼고(2026-11-17) 이 crate 는 다시 내보내기만 합니다(장부 recipe 그대로). |
| (premium-discount) `onnxruntime(-sys)` | — | logis-center 의 onnxruntime-rs 벤더 판, 실행 시 로드 (2026-11-17 premium-discount 로 옮김). 옮기면서 오래된 시험 대상 오류(`test_env_log`, bindgen 배치 시험의 null 역참조)와 libc 기호 경고를 고쳤습니다 |
| `crates/zena-avatar-mcp` | 투트랙 에셋 | (2026-12-08부터 메시 · 수학 · VRM · SD 스탬프 · forge 의 핵심 구현은 louis-vision `lv-avatar` · `lv-sds` 를 쓰고 이 crate 는 MCP 서비스 · 카탈로그 접착부를 유지합니다.) CAD/에디터 UI 없는 **헤드리스 MCP** 에셋 파이프라인. MCP(JSON-RPC 2.0, stdio) 클라이언트·서버, Track A **SolidCraft 브리지**(`solidcraft-cli mcp`의 `batch`/`export glb`)와 SolidCraft가 없을 때 같은 결과를 내는 내장 파라메트릭 생성기(3D 감정 프롭·코칭 화살표·액세서리·VRM 이름 모프를 가진 로봇 제나), Track B-1 **SD(치비) 스탬프 합성기**(레이어 PNG 키트 또는 내장 절차 키트), Track B-2 **VRM 0.x/1.0** 표정·휴머노이드 메타데이터, glTF 리더/라이터와 스키닝 수학, 백그라운드 `AssetService`. `zena-subculture-mcp` 바이너리가 Track B를 MCP 도구로 노출합니다. [`docs/CHARACTER.md`](docs/CHARACTER.md) |
| (premium-discount) `premium-discount-*` | 공용 라이브러리 | premium-discount 저장소의 `crates/` 를 git 리비전으로 링크합니다: identity(hashId · 지갑) · verdict(PD-Verdict) · nav(접근성 번호) · schema(`cc` · `to`/`bcc` · 명령 계약) · filter(사전 욕설 필터) · mcp-protocol(`zena_avatar_mcp::protocol` 의 원본) · mcp(premium-discount-mcp 서버와 `PdSyncClient` · `SyncLoop`, 2026-11-17 이 저장소에서 옮겨 감) · sds(Welford · 스코프 백오프, `zena-sds` 가 씀) · manifest(고정 내려받기 검증, 아바타 카탈로그가 씀), 그리고 엔진 통합으로 옮겨 간 nlp · nms · quant · onnxruntime(-sys)(sensor · vision 은 이후 louis-vision `lv-screen` 으로 통합)와 새 relay(Relay Key · 신구 대체) · window(오버레이 창 계산 · 점 아래 창 찾기, `zena_core::window` 가 씀). [`docs/MASTER_PLAN_CRATES_UNIFICATION.md`](docs/MASTER_PLAN_CRATES_UNIFICATION.md) · [`docs/MASTER_PLAN_ENGINE_UNIFICATION_AND_VERSION_SYNC.md`](docs/MASTER_PLAN_ENGINE_UNIFICATION_AND_VERSION_SYNC.md) |
| `crates/zena-verdict` | 로컬 추천/비추천 | premium-discount 가 소유한 판정 규칙 **PD-Verdict v1**(축소 평균 → SDS 백오프 기준선 → tanh 상대 순위 → 히스테리시스 등급 + 절대 하한 → 5단계 grade · 이유 코드)의 Rust 구현. premium-discount `contracts/verdict_v1.json` 사본의 사례 19개를 서버 TypeScript · 파이썬 참조 구현과 같은 값으로 통과한다. 로컬 관측(결과 · 대화 피드백 · 수동 보정)에 돌리고 서버로 올리지 않는다. |
| `crates/raon-vision` | §2.2 | 화면 인코더는 louis-vision `lv-screen`(Raon-VE · google SigLIP2 이중 로더, 센서 · NaFlex 패치, 예산 천공 패스, 앵커 은행, 텍스트 타워)이고, 여기에는 단어 사전의 `vision` 노드를 앵커 은행 도메인으로 바꾸는 접착부(`vision_specs`, `LexiconAnchors::build`, 사전 틀의 `text::compute_anchors`)만 남았습니다 (2026-11-17 premium-discount `premium-discount-vision` 으로, 이후 louis-vision `lv-screen` 으로 옮김) |
| `apps/zena-lexicon` | — | 사전 CLI: `import`·`export`·`add`·`remove`·`search`·`show`·`candidates`·`history`·`rollback`·`anchors`·`nearest`·`stats` |
| `crates/raon-infer` | §2.4 | **Raon-1-nano 순전파**(RDA 18층 + MLA 6층 + Raon-mHC + PLE)를 candle로 구현했습니다. `cuda`/`rocm`/`vulkan`/`metal`/`flash-attn` 기능 플래그와 `Qntology/candle-rocm-vulkan` 포크를 씁니다. 그 밖에 GGUF 블록 디바이스 상주(`QMatMul`), **safetensors 로드 시점 피라미드 양자화**(GGUF 불필요), 프리픽스 상태 캐시, `raon-chat`, `raon-imatrix`가 들어 있습니다. [`docs/INFERENCE.md`](docs/INFERENCE.md) |
| `apps/raon-zena` | §5 | Windows 오버레이(350×450 마이크로 뷰포트). 구성 요소: winit, 단일 wgpu DX12 디바이스(DirectComposition), DXGI Desktop Duplication, Win32 레이어 플래그와 전역 단축키. **3패스 렌더러**(본체: 절차적 얼굴 / Track A `.glb` / Track B-1 2D / Track B-2 `.vrm` 툰 셰이딩·모프·스키닝 → 캐릭터 전용 이모티콘·3D 프롭 → 말풍선), **캐릭터 챗**(스트리밍 툴콜로 표정 선행·문장 단위 발화, 멀티턴 기억, 세션 요약, 능동적 말걸기, 오버레이 채팅창+IME), `--snapshot` 헤드리스 렌더 검사. 파이프라인 모듈: `pipeline`(캡처 → 프라이버시 상태기계 → 이벤트 센서 → 추적기 → 입력 PII 가드 → NLP-NMS 라우터 → 피드백 · 크레딧 · 600 ms 2트랙 RAG · 선제 5-게이트 코칭), `browser_uia`(확장 프로그램 없는 비동기 UIA 브라우저 감시 · 탭 `cc` 격리 · 시크릿 가드 · CommitGuard 배지), `watcher`(주기적 화면 감시), `pd_bridge`(premium-discount 동기화 · 선택 책 · 구역 금고 · 퇴장 후 로컬 요약 사이드카), `llm`(Lv3 백엔드), `capture` · `lexicon` · `assets` · `win32` |
| `scripts/` | §0 A안 | 원본 가중치 병렬 다운로드와 SHA-256 검증(`fetch_models.sh`), llama.cpp `gguf-py` 교차 검증(`xcheck_gguf.py`), 공식 PyTorch 참조 로짓과 비교(`reference_logits.py`, `compare_logits.py`), 보정·평가 텍스트(`calibration/`) |
| `.github/workflows/cross-verify.yml` | — | CPU 테스트와 `vulkan`/`rocm`/`cuda`(apt CUDA 툴킷) 빌드 검사, Linux·Windows. PR 또는 수동 실행 시 동작합니다. |

## 최근 변경 (2026-11-21 ~ 12-09)

`git log` 기준 요약입니다. 속도 · 검증 수치는 각 커밋 메시지의 값이며, 이 README의 [실측 결과](#실측-결과-원본-가중치-이-저장소의-도구로-생성)와는 측정 환경이 다를 수 있습니다.

| 날짜 | 커밋 | 내용 |
|---|---|---|
| 12-09 | `d7fa762` (#21) | PD/LV v2 핀 동기화. **Doc 3 cascade 라우팅**: 요약 엔진 선택(Hangul + ASCII 외 문자는 `Qwen3.5-0.8B`, Tier-2 문자는 `Step2Base2B`), Track B-2 사전 가독성 게이트(`ApproachForRead`), `CoexistSim` 아래 GPU 임대(512 MiB 여유)와 양자화 지문 SDS scope, `google/embeddinggemma-2` 768D + Int8 MRL-256 `Mrl256Bank`, 다중 앱 궤적 천공 요약(`PERFORATION_BUDGET = 0.65`). **퇴장 후 로컬 코스 요약 사이드카**(PD-LC-01): 요약은 로컬 JSON에만 쓰고 `ZoneVault` · 원격 동기화로 보내지 않음 |
| 12-08 | `21f478e` (#20) | 캐릭터/아바타 파이프라인을 louis-vision `lv-sds` · `lv-avatar` 로 통합(`zena-avatar-mcp` 의 mesh · math · vrm · chibi · forge · solidcraft 와 `zena-core` 의 avatar · tools 구현 약 5,500줄 제거) |
| 12-05 | `0c24a4a` (#19) | `candle-rocm-vulkan` · louis-vision · premium-discount 핀 갱신 |
| 12-04 | `9e3a1fa` (#18) | NLP-NMS 라우터에 `syntactic_spans`, 홀수 부정 · 양보절 보류, 지연 span 벡터 중복 제거 연결 |
| 11-30 | `5a98c6f` (#17) | PD 공리 A1–A5 · 명제 T1–T4 반영: 관측된 마찰 함정 단조 강등과 UIA 비밀번호 필드 즉시 잠금(A1), 읽기 유예 · 차분한 나침반 · 시각 신뢰 게이트(A2/T1), `double_center_guarded` + `exclusive_assign_adaptive` 로 UIA 라벨 배정(A3), 캡처 중지 · 휘발 삭제 · 5초 노출 장부 파기 · 코칭 프라이버시 중단 · 2단계 CommitGuard(A4), 원인 기반 `root_cause_step_fault_mask`(A5), `loop_route` 표면 전환 계획과 ZoneVault 경계 전환(T2/T3) |
| 11-29 | `c0b0b78` (#16) | **선택 책(`UniversalChoiceBook`)과 구역 금고(`ZoneVault`)** 를 라이브 루프에 연결: 배지 선택 → 1-hop 결과(체류 · 8초 내 되돌아옴 · 도착 화면 마찰)로 기록, 앱을 떠나면 run 으로 닫아 64슬롯 금고(`<name>.zone_vault.json`, 해시와 분할 시간만)에 저장 |
| 11-23 | `25920fe` · `0f25202` | `zena-lexicon-cli` flash-attn 연결, `fetch_models.sh` 이식성, Windows GPU 스크립트, CUDA RDA/MLP 투영 · short_conv · mHC 라우팅 융합 |
| 11-22 | `87a9f5c` 외 | N:N 코스 · 체크포인트 v2(Phase 4–7), RTX 3050 CUDA 검증, KvState CUDA matmul/VRAM 수정, 단일 패스 RDA · zero-alloc 디코드 어텐션 · KV 사전 할당 |
| 11-21 | `209996c` · `a54c3c7` 외 | 최종 개선안 raon-zena 측(브리프, 코칭 게이트, 참조 해소, 노출 장부, 입력 PII 가드, 피드백 · 크레딧 · 입장)과 앱 연결(동기화 · RAG 경합 · 프라이버시 상태기계 · 선제 게이트 · 서랍/배지/UIA) |

## 저장소 간 관계 · 핀

raon-zena 는 3-Repo(`premium-discount` · `louis-vision` · `logis-center`)의 소비자입니다. 공용 엔진은 git 리비전으로 고정해 링크합니다(루트 `Cargo.toml` 기준).

| 대상 | 핀 | 용도 |
|---|---|---|
| `Qntology/premium-discount` | `584a4558a6750bd7ab0e529305b872c287d40a44` | `premium-discount-{identity,verdict,nav,schema,filter,mcp-protocol,mcp,sds,manifest,nlp,nms,window,relay,quant,distill}` |
| `Qntology/louis-vision` | `7b8dd8b7a89dee88a32ca1aec5a26e00f11d1551` | `lv-screen`(화면 센서 · SigLIP2), `lv-sds`, `lv-avatar`, `lv-core`, `lv-router`, `lv-spatial`, `lv-planar`(screen), `lv-agent` |
| `Qntology/candle-rocm-vulkan` | `15275278fb45b73f38e32f9ea6c300cc45d64295` | `[patch.crates-io]` 로 `candle-core` · `candle-nn` 대체(CUDA / ROCm / Vulkan / Metal, fused attention) |

- 이 핀들은 최신 `main`(2026-12-10 확인: premium-discount `c5564f4`, louis-vision `7501368`)보다 뒤처져 있습니다. 핀을 올릴 때는 `Cargo.toml` 의 모든 `rev` 와 `Cargo.lock` 을 함께 갱신하세요.
- 로컬 병행 개발은 `Cargo.toml` 맨 아래 주석 처리된 `[patch."https://github.com/Qntology/premium-discount"]` · `[patch."https://github.com/Qntology/louis-vision"]` 블록을 풀어 `../premium-discount`, `../louis-vision` 체크아웃으로 연결합니다.
- 3-Repo 공통 불변 규칙(직렬 실행, Tier 순도, Zero-digit 정부 ID, 루프백/RFC1918 한정 네트워크, 홀드아웃 봉인, 게이트 완화 금지 등)은 상위 `CLAUDE.md` / `AGENTS.md` 를 따릅니다.

### 직렬 실행 (Rule 1)

빌드 · 테스트를 돌릴 때는 메모리 · 디스크 부족을 막기 위해 직렬로 실행하고 여유 디스크 10 GB 이상을 확인하세요. `scripts/*.bat` 은 이 값을 설정하지 않으므로 먼저 환경 변수를 지정합니다.

```powershell
$env:CARGO_BUILD_JOBS = "1"; $env:CARGO_PROFILE_DEV_DEBUG = "0"
cargo test --workspace -j 1 -- --test-threads=1
```

CI(`.github/workflows/cross-verify.yml`)는 `linux-cpu`(테스트), `linux-vulkan` · `linux-rocm` · `linux-cuda`(빌드 검사), `windows-cpu` · `windows-vulkan` · `windows-rocm`(빌드 검사) 매트릭스로 동작합니다.

## 빠른 시작

```bash
scripts/fetch_models.sh models
```

```bash
cargo build --release
```

```bash
./target/release/raon-quant vision --model-dir models/KRAFTON/Raon-VisionEncoder --out out/raon-ve-vision.pyramid.gguf
```

```bash
./target/release/raon-imatrix --safetensors models/KRAFTON/Raon-1-nano --calib scripts/calibration/raon_calib.txt --out out/raon-1-nano.imatrix.dat
```

```bash
./target/release/raon-quant nano --preset zena --imatrix out/raon-1-nano.imatrix.dat --model-dir models/KRAFTON/Raon-1-nano --out out/raon-1-nano.zena.gguf
```

```bash
cp models/KRAFTON/Raon-1-nano/tokenizer.json out/
```

```bash
./target/release/raon-chat --gguf out/raon-1-nano.zena.gguf --device auto --prompt "보스가 내려찍기 할 때 어떻게 피해?"
```

GGUF로 변환하지 않고, 원본 safetensors를 로드하면서 바로 피라미드 양자화할 수도 있습니다. 처음 한 번만 블록을 만들어 `runtime-<프리셋>-<해시>/`에 저장하고(4코어 약 33초), 다음부터는 1초대에 올라갑니다. `logis-center`와 같은 런타임 캐시 방식이며 품질은 같습니다.

```bash
./target/release/raon-chat --safetensors models/KRAFTON/Raon-1-nano --quantize zena --imatrix out/raon-1-nano.imatrix.dat --device auto --prompt "보스가 내려찍기 할 때 어떻게 피해?"
```

```bash
cargo test --workspace --release
```

Windows 클라이언트는 아래 명령으로 실행합니다. `--features`로 GPU 백엔드를 고르며, 실행 중 stdin에 문장을 입력하면 제나에게 말을 걸 수 있습니다.
LanceDB 사전 저장소를 빌드하려면 `protoc`가 필요합니다(Ubuntu `apt install protobuf-compiler libprotobuf-dev`, Windows `winget install protobuf`).
`--no-default-features`로 빌드하면 DB 없이 JSON 사전만 씁니다.

Windows에서 CUDA 13.x로 `--features cuda`를 빌드하려면 `scripts\dev_cargo.bat` · `scripts\build_cargo.bat` · `scripts\check_cargo.bat` · `scripts\test_cargo.bat` (ROCm/Vulkan은 `*_rocm.bat` · `*_vulkan.bat`)를 쓰면 VS 개발자 셸(`vcvars64.bat`)과 `NVCC_CCBIN` · `NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor`가 자동으로 설정됩니다. 직접 실행할 때는 VS 개발자 셸에서 아래 환경 변수를 먼저 설정하세요.

```bash
set NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor
```

```bash
.\scripts\dev_cargo.bat --model models/KRAFTON/Raon-1-nano --quant-preset zena --llm-device auto --llm-idle 120 --screen models/KRAFTON/Raon-VisionEncoder --learn
# 또는 릴리스 실행:
cargo run --release -p raon-zena --features cuda,flash-attn -- --model models/KRAFTON/Raon-1-nano --quant-preset zena --llm-device auto --llm-idle 120 --screen models/KRAFTON/Raon-VisionEncoder --learn
```

첫 실행 때 사용자별 LanceDB 사전(`%LOCALAPPDATA%\RaonZena\lexicon.lance`)이 `data/zena_lexicon.json`으로 만들어집니다. 화면 도메인을 쓰려면 앵커를 한 번 계산해야 합니다. 이 단계에서만 텍스트 타워(0.7B)를 올립니다.

```bash
cargo run --release -p zena-lexicon-cli -- anchors --model models/KRAFTON/Raon-VisionEncoder --tokenizer models/timm/ViT-SO400M-16-SigLIP2-256/tokenizer.json
```

실행 중에도 사전을 고칠 수 있습니다. Zena가 3초 안에 다시 읽습니다.

```bash
cargo run --release -p zena-lexicon-cli -- add emotion.celebrate bias "드디어 깼다"
```

단축키:
- `Ctrl+Shift+Q`: 작별 인사 후 종료
- `Ctrl+Shift+H`: 숨기기 / 보이기
- `Ctrl+Shift+L`: 클릭 투과 모드와 드래그 모드 전환
- `Ctrl+Shift+T`: 오버레이 채팅창 열기 (한글 IME 지원, Enter 전송, Esc 닫기)

아바타 트랙과 액세서리는 말로 바꿀 수 있습니다("로봇 모드로 변신해 줘", "안경이랑 헤드셋 써 봐", "원래대로"). 시작 트랙은 `--track procedural|solidcraft|subculture-2d|subculture-3d`(3D는 `--vrm 파일.vrm` 필요), 2D 파츠 키트는 `--chibi-kit 폴더`로 지정합니다. SolidCraft(`solidcraft-cli`)가 PATH나 `C:\Program Files\SolidCraft`에 있으면 Track A 에셋을 그 MCP 서버로 만들고, 없으면 내장 생성기로 만듭니다. 침묵 후 먼저 말 걸기는 `--proactive 초`(0이면 끔), 대화 기억 길이는 `--history N`입니다.

렌더러를 창 없이 확인하려면 다음 명령으로 장면 몇 개를 PNG로 그립니다.

```bash
cargo run --release -p raon-zena -- --snapshot out/snapshots
```

NLP-NMS v2(기본 `--nlp auto`)는 granite 모델(`%LOCALAPPDATA%\RaonZena\models\granite-embedding-97m-multilingual-r2`)과 Stanza format 2 모델(`%LOCALAPPDATA%\RaonZena\models\stanza\ko`, `huggingface.co/Qntology/stanza-ko` 의 `format2` 폴더)이 있으면 씁니다. logis-center 가 이미 받은 폴더도 찾습니다. ONNX Runtime 은 실행 파일 옆, `ORT_DYLIB_PATH`, 또는 개발 빌드가 받아 둔 공식 1.28.0 에서 실행 시 불러옵니다. 오프라인 빌드는 `ORT_STRATEGY=skip` 을 쓰세요. 평가표는 다음 명령으로 봅니다.

```bash
cargo test --release -p nlp-nms-router --features stanza --test eval_ko -- --nocapture
```

## 실측 결과 (원본 가중치, 이 저장소의 도구로 생성)

| 모델 | 원본 | 산출 GGUF | 상주(Device) | 디스크 gather | 시간(4코어 CPU) |
|---|---|---|---|---|---|
| Raon-1-nano + MTP, PRD 원안 | 7.06 GB BF16 (3.13B + 55M) | 2,173 MiB | **905 MiB** (949 MB) | 1,261 MiB (`embed_tokens`, PLE 테이블) | 185 s |
| Raon-1-nano + MTP, `--preset zena` + imatrix | 같음 | 3,018 MiB | **994 MiB** | 2,022 MiB (PLE Q8_0) | 약 190 s |
| Raon-VisionEncoder (비전 타워만) | 4.54 GB F32 (1.14B) | 320 MiB | **320 MiB** | — (텍스트 타워 0.708B 제외) | 26 s |

계층별 가중 상대오차 ‖x̂−x‖/‖x‖:

| 계층 | 형식 | 상대오차 |
|---|---|---|
| T1 | F32 / BF16 원본 | 0 |
| T2 | Q8_0 | 0.51% |
| T3 | Q6_K | 1.76% |
| T4 | Q4_K | 7.2% |

공식 PyTorch 구현 대비 품질(278개 위치, KL 평균 / top-1):

| 레시피 | KL | top-1 |
|---|---|---|
| 원본 가중치 (정확 모드, 구현 검증) | 2.6e-11 | 100% |
| PRD 원안 | 0.100 | 87.1% |
| `--preset zena` + imatrix | **0.0235** | **91.4%** |

자세한 내용은 [`docs/QUANTIZATION.md`](docs/QUANTIZATION.md), [`docs/INFERENCE.md`](docs/INFERENCE.md), [`docs/reports/`](docs/reports)에 있습니다.

검증 방법:
- 다운로드한 원본 파일 5개의 SHA-256이 HF 공개값과 일치합니다.
- 독립 구현인 llama.cpp `gguf-py`로 읽어 dequant해도 같은 오차가 재현됩니다. 이로써 ggml 비트 호환성을 확인했습니다.
- 커널 자가 검증 결과 최대 오차는 6.2e-7입니다(기준 1e-3).
- 실제 Nano 가중치에서 절삭 head(24,847행)와 가드로 구한 argmax가 전체 259,840행 argmax와 일치합니다.
- 공식 HF 구현(`trust_remote_code`, float32)과 우리 candle 구현의 로짓이 278개 위치 모두에서 일치합니다.

## 현재 범위와 한계

PRD의 가정 중 실제 모델·코드로 확인한 결과 다르거나 추가 작업이 필요한 항목입니다. 상세는 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#prd-가정-검증-결과)에 있습니다.

1. **Raon-OpenTTS-0.3B를 그대로 쓸 수 없습니다.**
   - **영어 전용**이고 라이선스가 **CC-BY-NC-4.0(비상업)** 입니다.
   - 가중치가 safetensors가 아니라 5.4 GB 학습 체크포인트(`.pt`)입니다.
   - F5-TTS 계열 flow-matching이라 다단계 샘플링과 별도 보코더가 필요합니다.
   - 따라서 한국어 대사와 45 ms 목표에는 별도 TTS가 필요합니다.
2. **`mm_projector`가 존재하지 않습니다.** Raon-1-nano는 텍스트 전용입니다(chat template: "supports text content only"). 1152→1536 비전-언어 병합기는 공개되지 않았으므로 학습이 필요합니다. 현재는 비전·센서 결과를 텍스트 상황 설명으로 바꿔 프롬프트에 넣습니다.
3. **`kept_ids` 절삭 효과가 PRD 가정과 다릅니다.**
   - Raon 토크나이저는 원래 **96%가 한국어/영어**라서, 문자 영역 필터만으로는 4%만 줄어듭니다.
   - 그래서 빈도 상위 N개 상주(`--keep-top`, 기본 24,576)와 cold 행 클러스터 상한 검사를 넣어 **결과가 정확하도록** 했습니다.
   - 다만 실제 hidden state에서 가드가 cold 행의 **99.9%** 를 다시 계산했습니다. 1536차원에서는 상한이 거의 가지치기를 못 한다는 뜻입니다.
   - 그래서 추론 기본값은 전체 어휘 head(`--head full`, 정확)입니다. 절삭 head(`kept`)는 근사 옵션으로 남겼습니다.
4. **VRAM 예산이 목표를 넘습니다.**
   - Nano 상주는 PRD 원안 905 MiB, 품질 레시피 994 MiB로, 목표 890 MB보다 큽니다.
   - PRD 원안(MLP Q4_K)은 KL 0.10으로 품질 손실이 크고, 주원인은 초반 MLP층입니다. [`docs/INFERENCE.md`](docs/INFERENCE.md#오차-기여도) 참고.
   - GPU에서 정확한 `full` head를 쓰면 `embed_tokens` 404 MiB가 VRAM에 더 올라갑니다.
   - 비전은 320 MiB로, 목표 240 MB보다 큽니다. SO400M의 폭 1152와 4304가 256의 배수가 아니라 K-quant 패딩이 약 11% 생기기 때문입니다. 전부 Q4_K로 내려도 하한이 약 267 MB입니다.
5. **NLP-NMS 텍스트 모델은 Raon이 아닙니다.** NLP-NMS v2는 logis-center처럼 Stanza(형태·구문)와 granite-embedding-97m-multilingual-r2(임베딩)를 씁니다(둘 다 Apache-2.0). 모델이 없으면 의존성 없는 해시 n-gram 임베더와 규칙 분석기로 돌아갑니다. 93문장 한국어 평가 세트에서 v2는 74/93(79.6%), 명령 오탐 1회이고, v1은 64/93, 명령 오탐 9회입니다. 다만 어휘가 겹치지 않는 바꿔 말하기는 아직 38개 중 21개만 맞습니다.
6. **추론 엔진은 구현했지만 GPU 실측이 남았습니다.**
   - Raon-1-nano는 llama.cpp가 지원하지 않는 커스텀 아키텍처라 candle로 직접 구현했고, 공식 구현과 일치합니다.
   - CPU(이 환경, 4코어)에서는 2–2.7 tok/s로 메모리 대역폭에 묶입니다.
   - CUDA/ROCm/Vulkan 경로는 컴파일과 타입 체크만 했고, 실기 속도와 VRAM은 측정해야 합니다.
   - RDA 프리필은 호스트 스캔입니다. 포크의 fused GDN은 RDA 수식(키 채널별 감쇠, 쓰기 게이트)과 맞지 않습니다.
   - MTP 추측 디코딩 루프는 아직 없습니다.
   - 음성 입력(ASR) 모델도 스택에 없습니다.
7. **KPI는 검증하지 않았습니다.** 15 ms / 45 ms 지연과 RAM 25 MB는 Windows와 GPU 실기에서 측정해야 합니다. 이 환경(Linux 컨테이너, GPU 없음)에서는 Windows 타깃 `cargo check`까지만 했습니다.
8. **화면 감지는 CPU에서 느립니다.** 이 4코어 환경에서 비전 타워 한 번(F32)이 256패치 약 4.7초, 144패치 약 2.8초입니다. GPU에서는 전체 패스를 씁니다(실측은 남음). 화면 도메인 점수는 PIL로 그린 합성 화면 4종으로만 확인했습니다. 실제 게임·차트 화면에서 임계값(`min_score`)을 조정해야 합니다.

## 라이선스

이 저장소는 Apache-2.0입니다. 이식한 코드의 출처와 라이선스는 [`NOTICE`](NOTICE)에 있습니다. 모델 가중치는 저장소에 포함하지 않으며 각 모델의 라이선스를 따릅니다.
