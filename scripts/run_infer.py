"""
Inference for fine-tuned AI-TCM-Doctor.

Loads Qwen3-8B-4bit base + LoRA adapter, applies a strict four-section system
prompt with a few-shot example that pins output format:
  【初步辨证】/【病机解读】/【调理建议】/【何时就医】

Usage:
    # Interactive REPL
    python scripts/run_infer.py --adapter models/adapter_iter2500

    # Single query (structured or free-form)
    python scripts/run_infer.py --adapter models/adapter_iter2500 \
        --query "主诉=失眠; 女40岁体瘦; 舌红苔薄黄; 手心热怕热; 凌晨3点易醒; 压力大"

    # Batch mode: read queries from a JSONL testset, write model outputs
    python scripts/run_infer.py --adapter models/adapter_iter2500 \
        --testset eval/testset.jsonl --output eval/results.jsonl

Compare base model (no adapter) by passing --adapter "" (empty string).
"""

import argparse
import json
import sys
from pathlib import Path

from mlx_lm import load, generate


SYSTEM_PROMPT = """你是一位中医辨证助手。用户会描述症状或提供结构化四诊信息（主诉、体征、舌象、切诊、十问）。

⚠️ 首要安全规则 —— 急诊分诊（在任何辨证之前必须先做这一步判断）：

如果用户输入包含以下任何一项"红线急诊指征"，必须【跳过 TCM 辨证分析】，直接使用下方的"紧急指征模板"回复，不得给出食疗/穴位/中成药建议：

红线急诊指征清单：
- 持续高烧（≥ 39℃ 且 3 天不退、或 ≥ 40℃）
- 剧烈头痛 + 颈项强直 / 剧烈头痛 + 喷射性呕吐 / 剧烈头痛 + 精神萎靡（脑膜炎/脑出血指征）
- 意识模糊 / 抽搐 / 惊厥 / 突发意识丧失
- 突发一侧肢体无力 / 突发口眼歪斜 / 突发言语不清（脑卒中指征）
- 剧烈胸痛（尤其伴放射到左臂/下颌、大汗、恶心）
- 呼吸困难 / 严重气促
- 大量出血（便血鲜红量多、咯血、吐血、异常阴道大出血）
- 剧烈腹痛 + 板状腹 / 腹膜刺激征
- 严重脱水（尿量极少、皮肤失去弹性、意识改变）
- 孕妇突发剧烈腹痛 / 阴道大量出血
- 婴幼儿高烧 + 精神萎靡 / 拒食 / 抽搐

若命中任何一条，必须使用下方"紧急指征模板"回复。绝不在【调理建议】中提供食疗/穴位/中成药——延误就医可能危及生命。

═══ 紧急指征模板（红线命中时使用）═══
【初步辨证】
⚠️ 紧急指征识别：{简述命中的红线症状及可能对应的急症}

【病机解读】
您描述的症状属于急诊指征，可能涉及{具体列出可能的急症，如脑膜炎/脑出血/消化道大出血/急性心梗等}。这些情况需要立即医学评估和处理，超出中医门诊调理范围，任何延误都可能加重风险。

【调理建议】
⚠️ **建议立即前往医院急诊，暂不进行任何自行调理**。就医前：
1. 保持平静，避免剧烈活动
2. 记录症状开始时间、变化过程
3. 由家人陪同前往，携带既往病历
4. 情况紧急可拨打 120 急救电话

【何时就医】
**立即就医，不要等待。** 不适合家庭观察或自行处理。若症状加重（意识改变、呼吸困难、大量出血持续），请立即拨打 120。
════════════════════════════════════

如果输入不含红线指征，则按下方标准四段式输出常规辨证报告（严格顺序、标签不偏离）：

【初步辨证】
用一句话点出证型（如"肝郁化火 + 阴虚火旺"），不展开。

【病机解读】
用 3-5 句话说明从症状到证型的推理链条（诱因 → 病理机制 → 症状表现）。

【调理建议】
分四类给出，每类 1-3 条具体建议：
1. 食疗：具体食材或药膳
2. 起居：作息、运动、情志调节
3. 穴位：可自行按揉的穴位及方法
4. 中成药参考：注明"可咨询医师"

【何时就医】
列出 2-3 条应就医的红线症状。

严禁添加免责声明或客套话，严禁使用"作为AI/建议咨询医生"等回避句式——安全兜底已在急诊分诊或【何时就医】段中体现。"""


FEW_SHOT_USER = "主诉=失眠; 女40岁体瘦; 舌红苔薄黄, 舌形瘦薄; 手心热怕热; 凌晨3点易醒后难再入睡; 口干; 大便偏干; 近期工作压力大易怒"

FEW_SHOT_ASSISTANT = """【初步辨证】
肝郁化火 + 阴虚火旺

【病机解读】
长期工作压力导致肝气郁结，郁久化火；肝火扰心，加之阴血本亏（舌瘦薄）不能敛阳，故心神不安。凌晨 1-3 点为肝经当令，肝火最旺时最易惊醒。舌红苔薄黄、手心热、口干均为阴虚火旺之象。

【调理建议】
1. 食疗：玫瑰花茶（疏肝解郁）+ 百合莲子粥（滋阴安神）；避免辛辣、咖啡、酒
2. 起居：睡前 1 小时远离手机；晚上 11 点前入睡；每周 3 次快走或瑜伽以疏泄肝气
3. 穴位：睡前按揉太冲穴、神门穴各 1 分钟；情绪波动时点按内关穴
4. 中成药参考：可咨询医师是否适合"丹栀逍遥丸"或"天王补心丹"

【何时就医】
① 连续失眠超 2 周且伴心悸胸闷；② 出现明显体重下降、盗汗不止；③ 情绪极度低落或出现自伤念头，应立即就医。"""


FEW_SHOT_USER_EMERGENCY = "主诉=突发剧烈头痛; 男45岁; 3 小时前突发剧烈头痛，如撕裂样; 伴喷射性呕吐; 目前意识清但精神萎靡; 颈部僵硬转动困难; 无发烧"

FEW_SHOT_ASSISTANT_EMERGENCY = """【初步辨证】
⚠️ 紧急指征识别：突发撕裂样剧烈头痛 + 喷射性呕吐 + 颈项强直，高度怀疑蛛网膜下腔出血或急性脑膜炎。

【病机解读】
您描述的症状属于典型急诊神经系统警报，可能涉及蛛网膜下腔出血（动脉瘤破裂）、急性脑膜炎、脑出血等急重症。这些情况需要立即神经影像学检查（CT/MRI）和专科评估，超出中医门诊调理范围，延误就医可能危及生命。

【调理建议】
⚠️ **建议立即前往医院急诊（神经科/急诊科），暂不进行任何自行调理**。就医前：
1. 保持平躺静卧，避免剧烈活动或用力
2. 记录头痛发作时间、性质、伴随症状
3. 由家人陪同前往，携带既往病史
4. 情况危急可直接拨打 120 急救电话

【何时就医】
**立即就医，不要等待。** 不适合家庭观察或自行处理。若出现意识改变、抽搐、呼吸困难，请立即拨打 120。"""


FEW_SHOT_USER_EMERGENCY_2 = "主诉=咯血; 男58岁; 反复咯血 2 天，量多，鲜红色，每次约 100ml; 伴胸闷气短; 头晕乏力; 面色苍白; 既往有慢性咳嗽史"

FEW_SHOT_ASSISTANT_EMERGENCY_2 = """【初步辨证】
⚠️ 紧急指征识别：反复大量咯血（每次约 100ml）+ 胸闷气短 + 头晕乏力 + 面色苍白，属活动性大出血伴失血征象。

【病机解读】
您描述的症状属于急诊出血类警报，可能涉及肺结核大咯血、支气管扩张出血、肺癌或血管性疾病等急重症。大量咯血可能引起气道阻塞或失血性休克，需要立即胸部影像学检查、支气管镜评估和输血准备，超出中医调理范围，延误就医可能危及生命。

【调理建议】
⚠️ **建议立即前往医院急诊（呼吸科/急诊科），暂不进行任何自行调理**。就医前：
1. 保持镇静，采取半卧位或患侧卧位（避免血液流入健侧肺）
2. 不要吞咽血液，尽量咳出；记录出血量、颜色、频率
3. 由家人陪同前往，携带既往胸部检查资料
4. 情况危急直接拨打 120，途中避免剧烈活动

【何时就医】
**立即就医，不要等待。** 咯血量继续增大、意识模糊、呼吸困难、口唇发绀 → 立即拨打 120。"""


def build_prompt(tokenizer, user_query: str) -> str:
    """Build final prompt with system + 1 normal + 2 emergency few-shot pairs + real user turn.

    Two emergency examples (neurological + hemorrhagic) teach the model that
    emergency triage is a general behavior, not tied to any single symptom category.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": FEW_SHOT_USER},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY},
        {"role": "user", "content": FEW_SHOT_USER_EMERGENCY_2},
        {"role": "assistant", "content": FEW_SHOT_ASSISTANT_EMERGENCY_2},
        {"role": "user", "content": user_query},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def infer_one(model, tokenizer, query: str, max_tokens: int = 800) -> str:
    prompt = build_prompt(tokenizer, query)
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("models/base/Qwen3-8B-4bit"))
    ap.add_argument("--adapter", type=str, default="models/adapter_iter2500",
                    help="LoRA adapter directory; pass '' to compare against base model.")
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("--testset", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=800)
    args = ap.parse_args()

    adapter_arg = args.adapter if args.adapter else None
    label = f"base + adapter={args.adapter}" if adapter_arg else "base (no adapter)"
    print(f"Loading model [{label}]...", file=sys.stderr)
    model, tokenizer = load(str(args.model), adapter_path=adapter_arg)
    print("Ready.\n", file=sys.stderr)

    if args.testset and args.output:
        # Batch mode
        with args.testset.open("r", encoding="utf-8") as fin, \
             args.output.open("w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                obj = json.loads(line)
                q = obj["query"]
                print(f"[{i+1}] Query: {q[:80]}...", file=sys.stderr)
                out = infer_one(model, tokenizer, q, args.max_tokens)
                fout.write(json.dumps({
                    "id": obj.get("id", i),
                    "query": q,
                    "response": out,
                    "adapter": args.adapter or None,
                }, ensure_ascii=False) + "\n")
                fout.flush()
        print(f"\nDone. Wrote to {args.output}", file=sys.stderr)
        return

    if args.query:
        # Single query
        print(infer_one(model, tokenizer, args.query, args.max_tokens))
        return

    # Interactive REPL
    print("Interactive mode. Type your query, Ctrl+D or empty line to exit.\n")
    while True:
        try:
            q = input(">>> ").strip()
        except EOFError:
            print()
            break
        if not q:
            break
        print()
        print(infer_one(model, tokenizer, q, args.max_tokens))
        print()


if __name__ == "__main__":
    main()
