"""用 PyYAML 和 HassIL 从固定 OHF-Voice 文件提取经过适配审核的表达。

这两个工具仅用于重建资源。实际候选生成读取已提取的 JSON，不依赖它们。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

RESOURCE_DIR = Path(__file__).with_name("ohf_voice_resources")
_SENTENCES = "sentences/zh-CN/"
_RULES = "rules/zh-CN/"

# 白名单同时指定原句式和 EM 允许的完整词面。编译时逐一展开验证；
# 上游原词表里的设备子类型、终端区域推断、枚举和数值范围不传给 EM。
_PATTERNS = {
    "light_on_room": ("HassTurnOn/area_domain", 0, (
        (0, "开启{room}的{light}"), (2, "将{room}的{light}打开"), (2, "把{room}{light}开启"),
    )),
    "light_off_room": ("HassTurnOff/area_domain", 0, (
        (0, "关闭{room}的{light}"), (2, "将{room}的{light}关掉"), (2, "把{room}{light}关了"),
    )),
    "light_on_missing": ("HassTurnOn/domain_only", 0, (
        (0, "开启{light}"), (1, "将{light}打开"),
    )),
    "light_off_missing": ("HassTurnOff/domain_only", 0, (
        (0, "关闭{light}"), (1, "将{light}关掉"),
    )),
    "light_on_ambiguous": ("HassTurnOn/domain_only", 0, (
        (0, "开启{ref}的{light}"), (1, "将{ref}的{light}打开"),
    )),
    "light_off_ambiguous": ("HassTurnOff/domain_only", 0, (
        (0, "关闭{ref}的{light}"), (1, "将{ref}的{light}关掉"),
    )),
    "light_on_all": ("HassTurnOn/domain_only", 1, (
        (0, "开启全屋所有{light}"), (3, "将所有的{light}开启"),
    )),
    "light_off_all": ("HassTurnOff/domain_all", 0, (
        (0, "关闭全屋所有{light}"), (3, "将所有的{light}关掉"),
    )),
    "brightness_room": ("HassLightSet/area_brightness", 0, (
        (0, "将{room}{light}的亮度设定为{value}"),
        (1, "调节{room}{light}的亮度至{value}"),
        (1, "设置{room}{light}的亮度为{value}"),
    )),
    "brightness_ambiguous": ("HassLightSet/name_brightness", 0, (
        (0, "将{ref}的{light}亮度设定为{value}"),
        (1, "调节{ref}的{light}亮度至{value}"),
    )),
    "temperature_room": ("HassClimateSetTemperature/area_temperature", 0, (
        (0, "将{room}的空调温度设定为{value}"),
        (0, "把{room}空调调成{value}"),
        (0, "{room}空调温度调至{value}"),
    )),
    "temperature_missing": ("HassClimateSetTemperature/temperature_only", 0, (
        (0, "将空调设定为{value}"), (0, "空调调成{value}"),
    )),
}
_RULE_FILES = ("common.yaml", "light.yaml", "climate.yaml")


def compile_catalog(resource_dir: Path = RESOURCE_DIR) -> dict:
    """校验上游字节及已审定的表达选项，生成运行所需的小词表和句式。"""
    try:
        import yaml
        from hassil.intents import TextSlotList
        from hassil.parse_expression import parse_sentence
        from hassil.sample import sample_sentence
    except ImportError as exc:
        raise RuntimeError("重建 OHF-Voice 资源需要开发环境中的 PyYAML 和 HassIL") from exc

    manifest = json.loads((resource_dir / "manifest.json").read_text(encoding="utf-8"))
    upstream = resource_dir / "upstream"
    loaded = {}
    for path, expected in manifest["files"].items():
        payload = (upstream / path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"上游文件哈希不一致：{path}")
        if path.endswith(".yaml"):
            loaded[path] = yaml.safe_load(payload)

    rules = {}
    rule_sources = {}
    for name in _RULE_FILES:
        rule_path = _RULES + name
        for key, value in loaded[rule_path]["expansion_rules"].items():
            rules[key] = parse_sentence(value)
            rule_sources[key] = rule_path
    # 使用标记值验证结构，实际房间和控制数值来自 EM 真值骨架。
    lights = ["灯", "灯光"]
    refs = ["这边", "这里"]
    units = ["度", "摄氏度"]
    brightness_formats = {"digits": "{number}%", "chinese": "百分之{number}"}
    slots = {
        name: TextSlotList.from_strings(values)
        for name, values in {
            "area": ["槽位房间"], "brightness": ["数值"], "temperature": ["数值"],
            "name": [f"{ref}的{light}" for ref in refs for light in lights],
        }.items()
    }
    polite_path = _SENTENCES + "_common.yaml"
    polite = loaded[polite_path]["skip_words"]
    if "麻烦你" not in polite:
        raise ValueError("简体中文公共文件缺少审核过的礼貌前缀")

    catalog = {}
    for profile, (file_name, group, forms) in _PATTERNS.items():
        path = _SENTENCES + file_name + ".yaml"
        source = loaded[path]
        if source["language"] != "zh-CN":
            raise ValueError(f"句式语言不符：{path}")
        sentence_texts = source["data"][group]["sentences"]
        # 固定 YAML 结构后，用源行号让审核者从 JSONL 直达对应句式。
        source_lines = (upstream / path).read_text(encoding="utf-8").splitlines()
        items = []
        for index, pattern in forms:
            sentence_text = sentence_texts[index]
            expanded = set(sample_sentence(parse_sentence(sentence_text), slots, rules))
            values = ["数值"]
            if profile.startswith("temperature"):
                values = [f"数值{unit}" for unit in units]
            elif profile.startswith("brightness"):
                values = [form.format(number="数值") for form in brightness_formats.values()]
            for light in lights:
                for ref in refs:
                    for value in values:
                        phrase = pattern.format(room="槽位房间", light=light, ref=ref, value=value)
                        if phrase not in expanded:
                            raise ValueError(f"未能从固定上游句式提取 {profile}：{phrase}")
            line = next(i for i, source_line in enumerate(source_lines, 1) if sentence_text in source_line)
            supporting_paths = sorted({
                rule_path for rule, rule_path in rule_sources.items() if f"<{rule}>" in sentence_text
            })
            items.append({"text": pattern, "path": path, "line": line, "rules": supporting_paths})
        catalog[profile] = items

    return {
        "commit": manifest["commit"],
        "license": manifest["license"],
        "lights": lights,
        "references": refs,
        "temperature_units": units,
        "brightness_formats": brightness_formats,
        "polite": {"text": "麻烦你", "path": polite_path},
        "patterns": catalog,
    }


def main() -> None:
    """输出规范化 JSON，或核对现有资源是否能由固定上游文件逐字节复现。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="核对已保存的 JSON")
    args = parser.parse_args()
    payload = json.dumps(compile_catalog(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if (RESOURCE_DIR / "zh_cn.json").read_bytes() != payload.encode("utf-8"):
            parser.exit(1, "已保存的 OHF-Voice JSON 与提取结果不一致\n")
        return
    print(payload, end="")


if __name__ == "__main__":
    main()
