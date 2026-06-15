import csv
import json
import os
import re
from difflib import get_close_matches
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams


MODEL_PATH = os.environ.get("MODEL_PATH", "/root/mango_challenge/models/Qwen3.5-9B")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/root/mango_challenge/data"))
TEMPLATE_PATH = os.environ.get("TEMPLATE_PATH", "")
OUT_CSV = Path(os.environ.get("OUT_CSV", "/root/mango_challenge/outputs/qwen35_9b_full_vllm.csv"))
OUT_RAW = Path(os.environ.get("OUT_RAW", "/root/mango_challenge/outputs/qwen35_9b_full_vllm_raw.jsonl"))

LIMIT_VIDEOS = int(os.environ.get("LIMIT_VIDEOS", "0"))
START_INDEX = int(os.environ.get("START_INDEX", "0"))
FPS = float(os.environ.get("FPS", "0.5"))
MAX_PIXELS = int(os.environ.get("MAX_PIXELS", str(360 * 420)))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
NUM_FRAMES = int(os.environ.get("NUM_FRAMES", "8"))
FRAME_LONG_SIDE = int(os.environ.get("FRAME_LONG_SIDE", "448"))
FRAME_CACHE_DIR = Path(os.environ.get("FRAME_CACHE_DIR", "/root/mango_challenge/frame_cache"))

TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.9"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
ENFORCE_EAGER = os.environ.get("ENFORCE_EAGER", "0") == "1"

DIM_LABELS = {
    "主体位置": ["居中", "左侧", "右侧"],
    "主光方向": ["侧光", "正面", "逆光", "顶光", "底光"],
    "主导景深": ["中景深", "浅景深", "深景深"],
    "光质": ["柔光", "硬光", "混合光质"],
    "反差等级": ["中反差", "高反差", "低反差"],
    "垂直视角": ["平视", "俯拍", "仰拍", "顶视"],
    "垂直视角变化": [
        "平视 -> 平视", "平视 -> 俯拍", "平视 -> 仰拍", "平视 -> 顶视",
        "俯拍 -> 平视", "俯拍 -> 俯拍", "俯拍 -> 仰拍", "俯拍 -> 顶视",
        "仰拍 -> 平视", "仰拍 -> 俯拍", "仰拍 -> 仰拍", "仰拍 -> 顶视",
        "顶视 -> 平视", "顶视 -> 俯拍", "顶视 -> 仰拍", "顶视 -> 顶视",
    ],
    "对焦动态": ["跟焦", "固定焦点", "移焦"],
    "摄影机运动": [
        "静止", "推进", "拉出", "弧形运动", "上升", "右摇", "向右平移", "上仰",
        "左摇", "向左平移", "下降", "下俯", "镜头旋转", "变焦推近", "变焦拉远", "滑动变焦",
    ],
    "时间结构": ["连续", "跳切"],
    "景别": ["全景", "中景", "中近景", "近景", "中远景", "极远景", "极特写"],
    "景别变化": [
        "全景 -> 全景", "全景 -> 中景", "全景 -> 中近景", "全景 -> 近景", "全景 -> 中远景", "全景 -> 极远景", "全景 -> 极特写",
        "中景 -> 全景", "中景 -> 中景", "中景 -> 中近景", "中景 -> 近景", "中景 -> 中远景", "中景 -> 极远景", "中景 -> 极特写",
        "中近景 -> 全景", "中近景 -> 中景", "中近景 -> 中近景", "中近景 -> 近景", "中近景 -> 中远景", "中近景 -> 极远景", "中近景 -> 极特写",
        "近景 -> 全景", "近景 -> 中景", "近景 -> 中近景", "近景 -> 近景", "近景 -> 中远景", "近景 -> 极远景", "近景 -> 极特写",
        "中远景 -> 全景", "中远景 -> 中景", "中远景 -> 中近景", "中远景 -> 近景", "中远景 -> 中远景", "中远景 -> 极远景", "中远景 -> 极特写",
        "极远景 -> 全景", "极远景 -> 中景", "极远景 -> 中近景", "极远景 -> 近景", "极远景 -> 中远景", "极远景 -> 极远景", "极远景 -> 极特写",
        "极特写 -> 全景", "极特写 -> 中景", "极特写 -> 中近景", "极特写 -> 近景", "极特写 -> 中远景", "极特写 -> 极远景", "极特写 -> 极特写",
    ],
    "景深变化": [
        "浅景深 -> 浅景深", "浅景深 -> 中景深", "浅景深 -> 深景深",
        "中景深 -> 浅景深", "中景深 -> 中景深", "中景深 -> 深景深",
        "深景深 -> 浅景深", "深景深 -> 中景深", "深景深 -> 深景深",
    ],
    "构图模式与框式装置": ["无明显主导构图", "对称构图", "三分法", "过肩框式构图", "引导线", "负空间"],
    "色温 / 整体冷暖倾向": ["中性", "冷", "暖"],
    "色温变化": [
        "中性 -> 中性", "中性 -> 冷", "中性 -> 暖",
        "冷 -> 中性", "冷 -> 冷", "冷 -> 暖",
        "暖 -> 中性", "暖 -> 冷", "暖 -> 暖",
    ],
    "镜头透视变化": [
        "广角 -> 广角", "广角 -> 中焦", "广角 -> 长焦", "广角 -> 超广角",
        "中焦 -> 广角", "中焦 -> 中焦", "中焦 -> 长焦", "中焦 -> 超广角",
        "长焦 -> 广角", "长焦 -> 中焦", "长焦 -> 长焦", "长焦 -> 超广角",
        "超广角 -> 广角", "超广角 -> 中焦", "超广角 -> 长焦", "超广角 -> 超广角",
    ],
    "镜头透视类型": ["广角", "中焦", "长焦", "超广角"],
}

FALLBACK_LABELS = {
    "主体位置": "居中",
    "主光方向": "侧光",
    "主导景深": "中景深",
    "光质": "柔光",
    "反差等级": "中反差",
    "垂直视角": "平视",
    "垂直视角变化": "平视 -> 平视",
    "对焦动态": "跟焦",
    "摄影机运动": "静止",
    "时间结构": "连续",
    "景别": "全景",
    "景别变化": "全景 -> 全景",
    "景深变化": "中景深 -> 中景深",
    "构图模式与框式装置": "无明显主导构图",
    "色温 / 整体冷暖倾向": "中性",
    "色温变化": "中性 -> 中性",
    "镜头透视变化": "中焦 -> 中焦",
    "镜头透视类型": "广角",
}

DIM_HINTS = {
    "主体位置": "判断主要人物或主要物体在画面中的平均位置。若主体在多数帧中位于中间区域选居中，明显偏左选左侧，明显偏右选右侧。",
    "主光方向": "根据主要照明方向判断。观察人物或主体受光面、阴影方向和逆光轮廓。",
    "主导景深": "判断主体与背景的虚化程度。背景明显虚化选浅景深，前后景都较清晰选深景深，介于两者选中景深。",
    "光质": "判断光线边缘和阴影硬度。阴影边缘柔和选柔光，阴影清晰锐利选硬光，画面同时有明显软硬光源选混合光质。",
    "反差等级": "判断明暗对比强弱。高光与阴影差异很大选高反差，画面灰平柔和选低反差，一般情况选中反差。",
    "垂直视角": "判断摄影机相对主体的垂直角度。平视、俯拍、仰拍或顶视，以多数帧最明显的视角为准。",
    "垂直视角变化": "先判断第1帧垂直视角，再判断最后1帧垂直视角，输出 起始状态 -> 结束状态。",
    "对焦动态": "比较8帧中焦点是否变化。焦点一直稳定选固定焦点，焦点跟随运动主体选跟焦，焦点从一个对象或距离转移到另一个对象或距离选移焦。",
    "摄影机运动": "重点比较8帧之间画面整体位移、缩放、旋转和视角变化。不要把主体自身运动误判为摄影机运动。",
    "时间结构": "判断镜头时间是否连续。画面动作和空间连续选连续，存在明显跳跃剪切或时间断裂选跳切。",
    "景别": "根据主体在画面中的大小和取景范围判断景别，以多数帧的主导景别为准。",
    "景别变化": "先判断第1帧景别，再判断最后1帧景别，输出 起始景别 -> 结束景别。",
    "景深变化": "先判断第1帧景深，再判断最后1帧景深，输出 起始景深 -> 结束景深。",
    "构图模式与框式装置": "判断画面主导构图方式。若没有明显三分、对称、过肩、引导线或负空间，选无明显主导构图。",
    "色温 / 整体冷暖倾向": "判断画面整体色彩冷暖，以多数帧的整体色温为准。",
    "色温变化": "先判断第1帧整体色温，再判断最后1帧整体色温，输出 起始色温 -> 结束色温。",
    "镜头透视变化": "先判断第1帧镜头透视类型，再判断最后1帧镜头透视类型，输出 起始透视 -> 结束透视。",
    "镜头透视类型": "判断画面透视压缩或夸张程度。广角透视空间夸张，长焦空间压缩，中焦接近自然视角，超广角畸变更强。",
}


def video_sort_key(path):
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.name)


def find_template_path():
    if TEMPLATE_PATH:
        path = Path(TEMPLATE_PATH)
        if not path.exists():
            raise FileNotFoundError(f"TEMPLATE_PATH does not exist: {path}")
        return path

    candidates = sorted(DATA_DIR.rglob("validation_for_players.jsonl"))
    if not candidates:
        candidates = sorted(DATA_DIR.rglob("*for_players.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"No validation_for_players.jsonl or *for_players.jsonl found under {DATA_DIR}"
        )
    return candidates[0]


def load_template_rows(template_path):
    rows = []
    with Path(template_path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            video_file = row.get("video_file", "").strip()
            dimension = row.get("dimension", "").strip()
            if not video_file or not dimension:
                raise ValueError(f"Bad template row at line {line_no}: {row}")
            if dimension not in DIM_LABELS:
                raise ValueError(f"Unknown dimension at line {line_no}: {dimension}")
            rows.append({"video_file": video_file, "dimension": dimension, "line_no": line_no})
    return rows


def group_template_rows(rows):
    grouped = {}
    order = []
    for row in rows:
        video_file = row["video_file"]
        if video_file not in grouped:
            grouped[video_file] = []
            order.append(video_file)
        grouped[video_file].append(row)
    order.sort(key=video_sort_key_from_name)
    return [(video_file, grouped[video_file]) for video_file in order]


def video_sort_key_from_name(video_file):
    stem = Path(video_file).stem
    return (0, int(stem)) if stem.isdigit() else (1, video_file)


def build_prompt(dimension):
    labels = DIM_LABELS[dimension]
    label_text = "\n".join(f"- {label}" for label in labels)
    return f"""你是影视镜头语言标注员。请仔细观察这段单镜头短视频按时间顺序均匀采样的 {NUM_FRAMES} 帧画面，并判断镜头语言属性。

当前只判断一个维度：「{dimension}」

判断要点：
{DIM_HINTS.get(dimension, "根据画面内容选择最符合的候选标签。")}

候选标签：
{label_text}

输出要求：
1. 只输出一个候选标签原文。
2. 不要输出 JSON。
3. 不要 Markdown，不要解释，不要 Thinking Process。
4. 不要创造候选标签以外的标签。

输出例子：
{labels[0]}
"""


def strip_thinking(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"Thinking Process:.*?(?=\\{)", "", text, flags=re.S)
    return text.strip()


def extract_json_object(text):
    text = strip_thinking(text)
    fenced = re.search(r"```(?:json)?\\s*(\\{.*?\\})\\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        obj = json.loads(text[start : end + 1])
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def normalize_label(dimension, value):
    if dimension not in DIM_LABELS:
        return None
    labels = DIM_LABELS[dimension]
    value = str(value).strip()
    for label in labels:
        if value == label or label in value:
            return label
    match = get_close_matches(value, labels, n=1, cutoff=0.6)
    return match[0] if match else None


def normalize_required_label(dimension, value):
    label = normalize_label(dimension, value)
    return label if label is not None else FALLBACK_LABELS[dimension]


def resize_long_side(image, long_side):
    width, height = image.size
    current_long_side = max(width, height)
    if current_long_side <= 0:
        return image
    scale = long_side / current_long_side
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def frame_cache_path(video_path):
    return FRAME_CACHE_DIR / video_path.stem


def extract_frames(video_path):
    cache_dir = frame_cache_path(video_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = [cache_dir / f"{idx:03d}.jpg" for idx in range(NUM_FRAMES)]
    if all(path.exists() for path in frame_paths):
        return frame_paths

    try:
        from decord import VideoReader, cpu

        reader = VideoReader(str(video_path), ctx=cpu(0))
        total = len(reader)
        if total <= 0:
            raise RuntimeError(f"No frames in video: {video_path}")
        if NUM_FRAMES <= 1:
            indices = [total // 2]
        else:
            indices = [round(i * (total - 1) / (NUM_FRAMES - 1)) for i in range(NUM_FRAMES)]
        frames = reader.get_batch(indices).asnumpy()
        for path, frame in zip(frame_paths, frames):
            image = Image.fromarray(frame).convert("RGB")
            image = resize_long_side(image, FRAME_LONG_SIDE)
            image.save(path, quality=90)
        return frame_paths
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            raise RuntimeError(f"No frames in video: {video_path}")
        if NUM_FRAMES <= 1:
            indices = [total // 2]
        else:
            indices = [round(i * (total - 1) / (NUM_FRAMES - 1)) for i in range(NUM_FRAMES)]

        for path, index in zip(frame_paths, indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f"Failed to read frame {index} from {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame).convert("RGB")
            image = resize_long_side(image, FRAME_LONG_SIDE)
            image.save(path, quality=90)
        cap.release()
        return frame_paths


def load_frame_images(video_path):
    return [Image.open(path).convert("RGB") for path in extract_frames(video_path)]


def make_vllm_input(processor, video_path, dimension):
    frame_paths = extract_frames(video_path)
    messages = [
        {
            "role": "user",
            "content": [
                *({"type": "image", "image": str(path)} for path in frame_paths),
                {"type": "text", "text": build_prompt(dimension)},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return {
        "prompt": prompt,
        "multi_modal_data": {"image": load_frame_images(video_path)},
    }


def predict_video(llm, processor, sampling_params, video_path):
    raise RuntimeError("predict_video is no longer used; use predict_dimension")


def predict_dimension(llm, processor, sampling_params, video_path, dimension):
    llm_input = make_vllm_input(processor, video_path, dimension)
    outputs = llm.generate([llm_input], sampling_params=sampling_params)
    raw = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    label = normalize_required_label(dimension, strip_thinking(raw))
    return label, raw


def main():
    template_path = find_template_path()
    template_rows = load_template_rows(template_path)
    grouped = group_template_rows(template_rows)
    if START_INDEX < 0:
        raise ValueError("START_INDEX must be >= 0")
    if START_INDEX:
        grouped = grouped[START_INDEX:]
    if LIMIT_VIDEOS > 0:
        grouped = grouped[:LIMIT_VIDEOS]
    if not grouped:
        raise RuntimeError(f"No template rows selected from {template_path}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    selected_rows = sum(len(rows) for _video_file, rows in grouped)
    print(f"Template: {template_path}")
    print(f"Videos: {len(grouped)}")
    print(f"Template rows: {selected_rows}")
    print(f"start_index={START_INDEX}, limit_videos={LIMIT_VIDEOS}")
    print(f"fps={FPS} (unused in frame mode), max_pixels={MAX_PIXELS} (unused in frame mode)")
    print(f"num_frames={NUM_FRAMES}, frame_long_side={FRAME_LONG_SIDE}, max_new_tokens={MAX_NEW_TOKENS}")
    print(
        "vllm:",
        f"tensor_parallel_size={TENSOR_PARALLEL_SIZE}",
        f"gpu_memory_utilization={GPU_MEMORY_UTILIZATION}",
        f"max_model_len={MAX_MODEL_LEN}",
        f"enforce_eager={ENFORCE_EAGER}",
    )

    print("Loading processor/vLLM...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        enforce_eager=ENFORCE_EAGER,
        limit_mm_per_prompt={"video": 0, "image": NUM_FRAMES},
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_NEW_TOKENS,
    )
    print("Loaded")

    with OUT_CSV.open("w", encoding="utf-8", newline="") as csv_file, OUT_RAW.open(
        "w", encoding="utf-8"
    ) as raw_file:
        writer = csv.DictWriter(csv_file, fieldnames=["video_file", "dimension", "label"])
        writer.writeheader()

        done = 0
        total = selected_rows
        for video_idx, (video_file, rows) in enumerate(grouped, 1):
            video_path = DATA_DIR / video_file
            if not video_path.exists():
                matches = list(DATA_DIR.rglob(video_file))
                video_path = matches[0] if matches else video_path

            for template_row in rows:
                dimension = template_row["dimension"]
                try:
                    label, raw = predict_dimension(
                        llm, processor, sampling_params, video_path, dimension
                    )
                    error = ""
                except Exception as exc:
                    label = FALLBACK_LABELS[dimension]
                    raw = ""
                    error = repr(exc)

                out_row = {
                    "video_file": video_file,
                    "dimension": dimension,
                    "label": label,
                }
                writer.writerow(out_row)
                csv_file.flush()

                raw_file.write(
                    json.dumps(
                        {
                            "video_file": video_file,
                            "video_path": str(video_path),
                            "dimension": dimension,
                            "label": label,
                            "raw": raw,
                            "error": error,
                            "line_no": template_row["line_no"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                raw_file.flush()
                done += 1
                print(
                    f"[video {video_idx}/{len(grouped)} row {done}/{total}] "
                    f"{video_file}/{dimension} -> {label}"
                    + (f" ERROR={error}" if error else "")
                )

    print(f"Saved CSV: {OUT_CSV}")
    print(f"Saved raw log: {OUT_RAW}")


if __name__ == "__main__":
    main()
