# 🖼️ Qwen2.5-VL CLI for Batch Image Captioning

이 저장소는 **Qwen2.5-VL** 모델을 이용해 **여러 이미지에 대해 일괄 캡션(batch captioning)** 을 수행할 수 있는 간단한 CLI 도구를 제공합니다.

---

## 🚀 주요 기능

- ✅ 폴더 내 이미지 파일을 자동으로 탐색  
- ✅ Qwen2.5-VL 모델을 사용하여 이미지 캡션 생성  
- ✅ 기존에 캡션이 존재하는 경우 자동으로 건너뜀 (--skip-existing)  
- ✅ 원하는 접두어(prefix)를 캡션 앞에 추가 가능 (--prefix)  
- ✅ 다양한 이미지 포맷 지원 (.jpg, .jpeg, .png, .webp 등)

---

## ⚙️ 사용 방법

### 1️⃣ 환경 준비
uv 공식 문서를 참고하여 설치: https://github.com/astral-sh/uv

---

### 2️⃣ 실행 명령어 예시

```
uv run qwen-caption \
  --in-dir dataset \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --pattern "*.jpg,*.jpeg,*.png,*.webp" \
  --skip-existing \
  --prefix "my_character, "
```

#### 매개변수 설명

| 옵션 | 타입 | 기본값 | 설명 |
|------|------|--------|------|
| --in-dir | str | (필수) | 이미지가 저장된 입력 폴더 경로 |
| --model | str | Qwen/Qwen2.5-VL-7B-Instruct | 사용할 Hugging Face 모델 ID |
| --pattern | str | "*.jpg,*.jpeg,*.png,*.webp" | 처리할 이미지 파일 확장자 패턴 (쉼표로 구분) |
| --prompt | str | 기본 프롬프트 | 캡션 생성을 위한 영어 프롬프트 |
| --max-new-tokens | int | 160 | 생성할 최대 토큰 수 (8~1024 사이) |
| --prefix | str | "" | 모든 캡션 앞에 추가할 접두어 |
| --suffix | str | "" | 모든 캡션 뒤에 추가할 접미어 |
| --skip-existing | bool | False | 이미 .txt 캡션 파일이 존재하면 건너뜀 |
| --max-side | int | 1280 | 이미지의 긴 변 픽셀 제한 |
| --max-mp | float | 2.0 | 이미지의 최대 메가픽셀 제한 (예: 2.0 → 약 200만 픽셀) |

---

## 📂 출력 형식

각 이미지 파일에 대해 같은 이름의 `.txt` 파일로 캡션이 저장됩니다.

예시:

```
dataset/
├── cat.jpg
├── cat.txt       # "my_character, a cute cat sitting on a sofa."
├── dog.png
├── dog.txt       # "my_character, a brown dog playing in the park."
```

---

## 🧠 모델 정보

- 모델명: Qwen/Qwen2.5-VL-7B-Instruct  
- 역할: 이미지 입력을 받아 자연어 설명(캡션)을 생성하는 멀티모달 비전-언어 모델  
- 라이선스: 모델 카드의 라이선스 정책을 반드시 확인하세요.

---

## 📋 참고

- Hugging Face를 통해 자동으로 모델이 다운로드됩니다.  
- 캡션의 품질은 모델 버전 및 GPU 성능에 따라 다를 수 있습니다.

---

## 🧑‍💻 예시 결과

| 이미지 | 생성된 캡션                                                |
|--------|-------------------------------------------------------|
| 🐱 cat.jpg | my_character, a cute cat lying on a soft blanket.     |
| ☕ coffee.png | my_character, a cup of coffee on a wooden table. |
