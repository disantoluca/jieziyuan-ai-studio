# -*- coding: utf-8 -*-
"""
Jieziyuan Orchestrator
Wires together:
ChineseTextAgent -> PromptComposer -> PainterAgent -> VisualCoach -> Curator

Usage:
    export DASHSCOPE_API_KEY="sk-..."
    python orchestrator.py --unit unit.json --subject "莲蕾（三段式）"
or
    python orchestrator.py --raw_text chinese_excerpt.txt --subject "莲蕾（三段式）"
"""

import os, sys, json, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

# Add search paths for uploaded agents
ROOT = Path(__file__).resolve().parent
sys.path.append("/mnt/data")
sys.path.append("/mnt/data/jieziyuan_painter_agent")

# Try importing user agents
try:
    import chinese_text_agent  # expected to expose: extract_units(text) -> dict OR parse_text(...)
except Exception as e:
    chinese_text_agent = None
    print("[warn] chinese_text_agent import failed:", e)

try:
    import prompt_composer_agent  # expected: compose_prompt(unit_dict) -> dict
except Exception as e:
    prompt_composer_agent = None
    print("[warn] prompt_composer_agent import failed:", e)

try:
    import visual_coach_agent  # expected: evaluate(image_paths: List[str]) -> dict
except Exception as e:
    visual_coach_agent = None
    print("[warn] visual_coach_agent import failed:", e)

from painter_agent import PainterAgent, PainterParameters  # from our created module


def load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_unit(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_to_unit(raw_text: str) -> Dict:
    """
    Use the user's chinese_text_agent if possible; else minimal fallback.
    """
    if chinese_text_agent:
        # Try common function names
        for fn in ("extract_units", "parse_text", "parse_units"):
            if hasattr(chinese_text_agent, fn):
                return getattr(chinese_text_agent, fn)(raw_text)
    # Fallback minimal unit
    return {
        "unit_id": "fallback_unit",
        "zh_title": "自动解析单元（简）",
        "goal": "依据文本自动生成教学单元",
        "key_points": ["起笔藏锋","转折连贯","收笔回锋"],
        "mistakes": ["线条忽粗忽细","转折过急"],
        "fixes": ["稳定运笔","转折处稍顿"],
        "refs": []
    }


def unit_to_prompt(unit: Dict, subject: Optional[str] = None) -> Dict:
    """
    Convert unit -> painter parameters using prompt_composer_agent if available.
    """
    subject = subject or unit.get("zh_title") or "国画主题"
    if prompt_composer_agent and hasattr(prompt_composer_agent, "compose_prompt"):
        return prompt_composer_agent.compose_prompt(unit, subject=subject)
    # Fallback prompt block
    return {
        "params": {
            "subject": subject,
            "style": ["guohua","xuan paper","fine line","zhongfeng"],
            "negative": ["油画","西式体积光影","3D渲染","摄影写实","水彩效果"],
            "aspect_ratio": "4:3",
            "steps": min(4, max(2, len(unit.get("key_points", [])))),
            "seed": 12345
        },
        "step_descriptions": [
            f"步骤{i+1}：{kp}。" for i, kp in enumerate(unit.get("key_points", [])[:4])
        ]
    }
def paint(prompt_block: Dict) -> Dict:
    """
    Generate images using tongyi_wanx_client (native DashScope API)
    """
    import sys
    from pathlib import Path
    parent = Path(__file__).parent.parent
    sys.path.insert(0, str(parent))
    
    from tongyi_wanx_client import TongyiWanxClient
    
    client = TongyiWanxClient()
    panels = []
    
    params = prompt_block["params"]
    subject = params["subject"]
    negative = ", ".join(params.get("negative", []))
    
    print(f"\nGenerating {len(prompt_block['step_descriptions'])} image panels...")
    
    for i, desc in enumerate(prompt_block["step_descriptions"], 1):
        print(f"\n[{i}/{len(prompt_block['step_descriptions'])}] {desc}")
        
        # Compose full prompt
        full_prompt = f"{subject}，国画风格，宣纸，细线条，中锋用笔。{desc}"
        
        try:
            result = client.generate_image(
                prompt=full_prompt,
                negative_prompt=negative,
                seed=params.get("seed", 0)
            )
            
            if result.get('status') == 'succeeded' and result.get('images'):
                image_url = result['images'][0]
                panels.append({
                    "step": i,
                    "path": image_url,
                    "description": desc,
                    "prompt": full_prompt
                })
                print(f"✓ Generated: {image_url}")
            else:
                print(f"✗ Failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"✗ Error generating panel {i}: {e}")
    
    return {
        "panels": panels,
        "final": panels[-1]["path"] if panels else ""
    }
def critique(generated: Dict) -> Dict:
    """
    Call user's visual_coach_agent if available; else return a light stub.
    """
    image_paths = [p["path"] for p in generated.get("panels", []) if "path" in p]
    if generated.get("final"):
        image_paths.append(generated["final"])
    if visual_coach_agent and hasattr(visual_coach_agent, "evaluate"):
        try:
            return visual_coach_agent.evaluate(image_paths)  # expected API
        except Exception as e:
            print("[warn] visual_coach_agent.evaluate failed:", e)
    # Fallback
    return {
        "score": {"strokes": 0.5, "ink": 0.5, "composition": 0.5, "overall": 0.5},
        "advice": [{"zh":"注意中锋与留白","en":"Mind centered strokes and voids"}]
    }


def curate(unit: Dict, prompt_block: Dict, generated: Dict, critique_result: Dict) -> Dict:
    asset_id = f"{prompt_block['params']['subject']}_{int(time.time())}"
    return {
        "asset_id": asset_id,
        "subject": prompt_block["params"]["subject"],
        "files": {
            "panels": [p["path"] for p in generated["panels"]],
            "final": generated.get("final","")
        },
        "prompt": prompt_block,
        "unit": unit,
        "qa": critique_result
    }


def save_card(card: Dict, out_dir: str = "./asset_cards") -> str:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    fp = p / f"{card['asset_id']}.json"
    fp.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(fp)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--unit", help="Path to a teaching unit JSON")
    src.add_argument("--raw_text", help="Path to a Chinese text excerpt")
    ap.add_argument("--subject", help="Override subject/title")
    args = ap.parse_args()

    if args.unit:
        unit = load_unit(args.unit)
    else:
        unit = text_to_unit(load_text(args.raw_text))

    prompt_block = unit_to_prompt(unit, subject=args.subject)
    generated = paint(prompt_block)
    critique_result = critique(generated)
    card = curate(unit, prompt_block, generated, critique_result)
    path = save_card(card)
    print(json.dumps({"asset_card": path, "final": generated.get("final","")}, ensure_ascii=False))

if __name__ == "__main__":
    main()
