"""
R2 — Flatten: 深嵌套 Tool Schema 自动扁平化


  DeepSeek 处理 >10 参数或嵌套深度 >2 的 JSON Schema 时容易丢参数。
  深层嵌套的参数对象被模型"遗忘"或错误构造。

机制:
  1. 检测 schema 深度/参数数量 → 超阈值触发扁平化
  2. 扁平化: 嵌套对象 → 点号表示法 (position.x, position.y)
  3. 反扁平化: 点号 key → 重建嵌套结构 (dispatch 前)
  4. 标记字段 required 保持

挂载点: Tool Registry schema 生成端 (热路径)

参考: Reasonix cache_shape.go normalizeToolSchemas + flatten adapter
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# ═══════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class FlattenConfig:
    """扁平化触发阈值"""
    max_depth: int = 2           # 超过此深度触发扁平化
    max_params: int = 10          # 超过此参数数触发扁平化
    separator: str = "."          # 点号分隔符
    preserve_required: bool = True  # 是否在描述中标注 required 字段


# ═══════════════════════════════════════════════════════════════
# Schema Flattener
# ═══════════════════════════════════════════════════════════════

class SchemaFlattener:
    """深嵌套 Schema → 点号表示法的双向转换器。

    使用方式:
        # 注册时: 检测 → 扁平化 → 写入 tool description
        if SchemaFlattener.should_flatten(schema):
            flat_schema = SchemaFlattener.flatten(schema)
            # 用 flat_schema 的 description 替换原 schema

        # dispatch 前: 反扁平化
        args = SchemaFlattener.unflatten(model_args, original_schema)
    """

    config: FlattenConfig = FlattenConfig()

    # ═══════════════════════════════════════════════════════
    # 检测
    # ═══════════════════════════════════════════════════════

    @classmethod
    def should_flatten(cls, schema: dict, config: FlattenConfig | None = None) -> bool:
        """判断 schema 是否需要扁平化。

        触发条件 (任一满足):
        - properties 嵌套深度 > max_depth
        - 叶节点参数总数 > max_params
        """
        cfg = config or cls.config

        properties = schema.get("properties", {})
        if not properties:
            return False

        depth = cls._max_depth(properties)
        if depth > cfg.max_depth:
            return True

        leaf_count = cls._count_leaf_params(properties)
        if leaf_count > cfg.max_params:
            return True

        return False

    @classmethod
    def _max_depth(cls, obj: dict, current: int = 0) -> int:
        """递归计算 properties 的最大嵌套深度。

        obj 可以是:
        - 一个 schema 对象 (含 "properties" key)
        - 一个 properties dict ({name: prop_def, ...})
        """
        if not isinstance(obj, dict):
            return current

        max_d = current

        # 检查是否有 "properties" key (schema 对象)
        props = obj.get("properties")
        if props and isinstance(props, dict):
            for prop_def in props.values():
                if isinstance(prop_def, dict):
                    d = cls._max_depth(prop_def, current + 1)
                    max_d = max(max_d, d)
        else:
            # obj 本身是 properties dict (values = prop definitions)
            # 或是一个没有 sub-properties 的 leaf prop
            for val in obj.values():
                if isinstance(val, dict):
                    sub_props = val.get("properties")
                    if sub_props and isinstance(sub_props, dict):
                        d = cls._max_depth(sub_props, current + 1)
                        max_d = max(max_d, d)
                    else:
                        # leaf node — doesn't add nesting depth
                        max_d = max(max_d, current + 1)

        return max_d

    @classmethod
    def _count_leaf_params(cls, properties: dict) -> int:
        """递归计算所有叶节点参数数量"""
        count = 0
        for prop_def in properties.values():
            if not isinstance(prop_def, dict):
                count += 1
                continue
            sub_props = prop_def.get("properties")
            if sub_props:
                count += cls._count_leaf_params(sub_props)
            else:
                count += 1
        return count

    # ═══════════════════════════════════════════════════════
    # 扁平化: 嵌套 → 点号
    # ═══════════════════════════════════════════════════════

    @classmethod
    def flatten(
        cls,
        schema: dict,
        config: FlattenConfig | None = None,
    ) -> dict:
        """将嵌套 schema 转换为点号表示法的平铺 schema。

        Args:
            schema: 原始 JSON Schema (含深层嵌套 properties)

        Returns:
            平铺后的 schema — 所有参数变为顶层字段，
            type 统一为 "object"，properties 中通过点号标记路径。

        Example:
            输入:
              {"type": "object", "properties": {
                "position": {"type": "object", "properties": {
                  "x": {"type": "number"}, "y": {"type": "number"}}},
                "size": {"type": "object", "properties": {
                  "w": {"type": "integer"}, "h": {"type": "integer"}}}}}

            输出:
              {"type": "object", "properties": {
                "position.x": {"type": "number",
                  "description": "(nested under position) x"},
                "position.y": {"type": "number",
                  "description": "(nested under position) y"},
                "size.w": {"type": "integer",
                  "description": "(nested under size) w"},
                "size.h": {"type": "integer",
                  "description": "(nested under size) h"}}}
        """
        cfg = config or cls.config
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        flat_props: dict[str, dict] = {}
        flat_required: list[str] = []

        cls._flatten_recursive(
            properties=properties,
            required_set=set(required),
            prefix="",
            separator=cfg.separator,
            preserve_required=cfg.preserve_required,
            flat_props=flat_props,
            flat_required=flat_required,
        )

        result = {
            "type": "object",
            "properties": flat_props,
        }
        if flat_required:
            result["required"] = flat_required

        for key in ("description", "title"):
            if key in schema:
                result[key] = schema[key]

        return result

    @classmethod
    def _flatten_recursive(
        cls,
        properties: dict,
        required_set: set[str],
        prefix: str,
        separator: str,
        preserve_required: bool,
        flat_props: dict[str, dict],
        flat_required: list[str],
    ) -> None:
        """递归遍历 properties，将嵌套展开为点号路径"""
        for prop_name, prop_def in properties.items():
            if not isinstance(prop_def, dict):
                continue

            full_key = f"{prefix}{separator}{prop_name}" if prefix else prop_name
            prop_type = prop_def.get("type", "string")
            sub_props = prop_def.get("properties")

            if prop_type == "object" and sub_props:
                # 嵌套对象 → 递归展开
                sub_required = set(prop_def.get("required", []))
                cls._flatten_recursive(
                    properties=sub_props,
                    required_set=sub_required,
                    prefix=full_key,
                    separator=separator,
                    preserve_required=preserve_required,
                    flat_props=flat_props,
                    flat_required=flat_required,
                )
            else:
                # 叶节点 → 添加到平铺属性
                flat_prop = dict(prop_def)
                if preserve_required:
                    # 标注嵌套路径 + required 状态
                    parts = full_key.split(separator)
                    parent_path = separator.join(parts[:-1]) if len(parts) > 1 else ""
                    is_required = prop_name in required_set
                    req_note = " [required]" if is_required else " [optional]"
                    orig_desc = prop_def.get("description", "")
                    flat_prop["description"] = (
                        f"(nested under {parent_path}){req_note} {orig_desc}".strip()
                        if parent_path and orig_desc
                        else f"(nested under {parent_path}){req_note}".strip()
                        if parent_path
                        else orig_desc
                    )

                flat_props[full_key] = flat_prop
                if preserve_required and prop_name in required_set:
                    flat_required.append(full_key)

    # ═══════════════════════════════════════════════════════
    # 反扁平化: 点号 → 嵌套
    # ═══════════════════════════════════════════════════════

    @classmethod
    def unflatten(
        cls,
        flat_args: dict[str, Any],
        original_schema: dict,
        config: FlattenConfig | None = None,
    ) -> dict[str, Any]:
        """将点号表示法的参数还原为原始嵌套结构。

        Args:
            flat_args: 模型返回的平铺参数 (e.g. {"position.x": 1, "position.y": 2})
            original_schema: 原始嵌套 Schema（用于验证结构）

        Returns:
            还原后的嵌套参数 (e.g. {"position": {"x": 1, "y": 2}})

        规则:
            "a.b.c": val → {"a": {"b": {"c": val}}}
            同名冲突: 如果 a 已经是 dict → 合并
        """
        cfg = config or cls.config
        sep = cfg.separator

        result: dict[str, Any] = {}

        for key, value in flat_args.items():
            if sep not in key:
                result[key] = value
                continue

            parts = key.split(sep)
            cls._set_nested(result, parts, value)

        return result

    @classmethod
    def _set_nested(cls, obj: dict, path: list[str], value: Any) -> None:
        """按路径设置嵌套值，自动创建中间字典。

        处理冲突: 如果路径中间节点已经是非 dict 值 → 覆盖为 dict
        """
        current = obj
        for i, key in enumerate(path[:-1]):
            if key not in current or not isinstance(current[key], dict):
                current[key] = {}
            current = current[key]
        current[path[-1]] = value

    # ═══════════════════════════════════════════════════════
    # 辅助
    # ═══════════════════════════════════════════════════════

    @classmethod
    def flatten_description(
        cls,
        schema: dict,
        config: FlattenConfig | None = None,
    ) -> str:
        """生成扁平化后的参数说明文本（用于追加到 tool description）。

        模型通过 description 理解每个参数的路径含义。
        """
        cfg = config or cls.config
        flat_schema = cls.flatten(schema, cfg)
        properties = flat_schema.get("properties", {})
        required_list = flat_schema.get("required", [])

        lines = ["Parameters (dot-notation = nested path):"]
        for name, prop in properties.items():
            ptype = prop.get("type", "string")
            desc = prop.get("description", "")
            req = " [REQUIRED]" if name in required_list else ""
            lines.append(f"  {name}: {ptype}{req} — {desc}")

        return "\n".join(lines)

    @classmethod
    def extract_flat_schema_keys(cls, original_schema: dict) -> list[str]:
        """提取扁平化后的所有叶节点键名列表。

        用于传给模型的 enum/提示。
        """
        if not cls.should_flatten(original_schema):
            props = original_schema.get("properties", {})
            return list(props.keys())

        flat_schema = cls.flatten(original_schema)
        return list(flat_schema.get("properties", {}).keys())
