"""Natural Thai dubbing & subtitle translation prompts and genre presets."""

from __future__ import annotations

import json
from typing import Any

from app.models.schemas import GenrePreset, GlossaryData, SubtitleSegment

GENRE_PRESETS: dict[str, dict[str, Any]] = {
    GenrePreset.SURVIVAL_HORROR.value: {
        "id": GenrePreset.SURVIVAL_HORROR.value,
        "name": "1. เอาชีวิตรอด / กฎสยองขวัญ / ปัจจุบัน",
        "short_name": "เอาชีวิตรอด / กฎสยองขวัญ",
        "description": "ภาษาพูดยุคปัจจุบัน ลุ้นระทึก กระชับ เป็นธรรมชาติ เหมาะกับแนว Rule Horror (规则怪谈), ดันเจี้ยนสยองขวัญ, วันสิ้นโลก",
        "pronoun_rules": (
            "- ใช้สรรพนามยุคปัจจุบันตามระดับความสนิทและอารมณ์: ผม/ฉัน/นาย/เธอ/แก/มึง/กู (ใช้คำหยาบเบา ๆ ได้ตามอารมณ์ตกใจหรือคับขัน เช่น เชี่ย, บ้าเอ๊ย, ซวยแล้ว)\n"
            "- ห้ามใช้คำโบราณอย่าง 'ข้า/เจ้า/ท่าน' ยกเว้นตัวละครที่เป็นผีโบราณหรือขุนนางยุคเก่า"
        ),
        "slang_guide": (
            "- 诡异 = สิ่งลี้ลับ / ตัวประหลาด / ภูตผี (เลือกให้ตรงบริบท เช่น เจอตัวเป็น ๆ ใช้ 'ตัวประหลาด')\n"
            "- 副本 = ดันเจี้ยน\n"
            "- 规则怪谈 = กฎสยองขวัญ / เรื่องเล่าสยองขวัญ\n"
            "- 卧槽 / 我靠 = เชี่ย! / บ้าเอ๊ย! / เฮ้ย!\n"
            "- 寄了 / 完蛋 = จบเห่แล้ว / ซวยแล้ว / ไม่รอดแน่\n"
            "- 贴脸 = โผล่มาประชิดหน้า / จ่อหน้า\n"
            "- 弹幕 / 直播间 = คอมเมนต์ / ห้องไลฟ์\n"
            "- 龙国 / 漂亮国 = ประเทศหลง (หรือจีน) / ประเทศเอ็ม (ตามบริบทเรื่อง)"
        ),
        "tone": "ตึงเครียด ลุ้นระทึก ฉับไว ใช้ภาษาปากที่คนไทยพูดจริงตอนตกใจหรือวิเคราะห์แผน",
    },
    GenrePreset.CULTIVATION_WUXIA.value: {
        "id": GenrePreset.CULTIVATION_WUXIA.value,
        "name": "2. กำลังภายใน / บำเพ็ญเซียน / โต้วหลัว",
        "short_name": "กำลังภายใน / บำเพ็ญเซียน",
        "description": "สำนวนจีนโบราณร่วมสมัย ทรงพลัง สละสลวย เหมาะกับอนิเมะจีน 3D แนวเซียน, โต้วหลัว, ฝ่ามิติ, ยุทธภพ",
        "pronoun_rules": (
            "- ใช้สรรพนามจีนโบราณให้ถูกอาวุโส: ข้า / เจ้า / ท่าน / ผู้น้อย / ผู้อาวุโส / ศิษย์พี่ / ศิษย์น้อง / ไอ้หนู / นังหนู / เดรัจฉาน (เวลาด่าศัตรู)\n"
            "- ห้ามหลุดใช้คำยุคปัจจุบันอย่าง 'ผม/ครับ/ค่ะ/โอเค'"
        ),
        "slang_guide": (
            "- 找死 = รนหาที่ตาย! / อยากตายนักใช่ไหม!\n"
            "- 蝼蚁 = พวกมดปลวก\n"
            "- 境界 / 修为 = ระดับพลัง / ตบะบำเพ็ญ\n"
            "- 突破 = ทะลวงระดับ / เลื่อนขั้น\n"
            "- 宗门 / 长老 = สำนัก / ผู้อาวุโส\n"
            "- 灵气 / 魂力 = ปราณวิญญาณ / พลังวิญญาณ\n"
            "- 放肆 = บังอาจ!\n"
            "- 滚 = ไสหัวไป!"
        ),
        "tone": "ทรงพลัง ดุดัน สละสลวย จังหวะจะโคนเหมือนนักพากย์อนิเมะจีน 3D มืออาชีพ ไม่เวิ่นเว้อจนพากย์ไม่ทัน",
    },
    GenrePreset.SYSTEM_COMEDY.value: {
        "id": GenrePreset.SYSTEM_COMEDY.value,
        "name": "3. ระบบ / เกม / คอมเมดี้",
        "short_name": "ระบบ / เกม / คอมเมดี้",
        "description": "ภาษาพูดวัยรุ่น ตบมุกไว กวน ๆ สนุกสนาน เหมาะกับแนวระบบ (系统), เกมออนไลน์, AI 漫剧 สายฮา/สายเทพทรู",
        "pronoun_rules": (
            "- ใช้สรรพนามเป็นกันเอง กวน ๆ ได้เต็มที่: ฉัน/ผม/นาย/เธอ/เอ็ง/แก/พี่ชาย/ลูกพี่ (กับระบบใช้ 'ระบบ' หรือ 'แก/นาย')\n"
            "- ข้อความแจ้งเตือนระบบให้กระชับชัดเจน เช่น 'ติ๊ง! ภารกิจสำเร็จ รับรางวัล...'"
        ),
        "slang_guide": (
            "- 系统 = ระบบ\n"
            "- 外挂 / 开挂 = สูตรโกง / เปิดโปร\n"
            "- 氪金 = เติมเงิน / สายเปย์\n"
            "- 大佬 = เทพ / ขาใหญ่ / ลูกพี่\n"
            "- 舔狗 = สายเปย์ง้อสาว / หมาเลีย\n"
            "- 666 / 牛逼 = โคตรเทพ / เอาเรื่อง / สุดจัด\n"
            "- 卧槽 = เชี่ย! / เฮ้ยเอาจริงดิ!\n"
            "- 社死 = อายแทบแทรกแผ่นดินหนี"
        ),
        "tone": "สนุกสนาน ตบมุกเข้าจังหวะ ภาษาปากวัยรุ่นไทยที่เป็นธรรมชาติ ไม่แข็งเป็นภาษาเขียน",
    },
}


def get_preset_meta(preset: GenrePreset | str) -> dict[str, Any]:
    key = preset.value if isinstance(preset, GenrePreset) else str(preset)
    return GENRE_PRESETS.get(key, GENRE_PRESETS[GenrePreset.SURVIVAL_HORROR.value])


def format_glossary_for_prompt(glossary: GlossaryData) -> str:
    """Render GlossaryData into a compact, clear reference block for the LLM."""
    lines: list[str] = []
    if glossary.characters:
        lines.append("### รายชื่อตัวละครและสรรพนาม (ต้องใช้ให้ตรงทุกบรรทัด):")
        for c in glossary.characters:
            parts = [f"- {c.zh} => {c.th}"]
            if c.role:
                parts.append(f"({c.role})")
            if c.gender and c.gender != "unknown":
                parts.append(f"[{c.gender}]")
            if c.pronouns:
                parts.append(f"| สรรพนาม: {c.pronouns}")
            if c.notes:
                parts.append(f"| หมายเหตุ: {c.notes}")
            lines.append(" ".join(parts))

    if glossary.terms:
        lines.append("\n### ศัพท์เฉพาะ / ระดับพลัง / สกิล / สถานที่ (ต้องใช้ให้คงที่):")
        for t in glossary.terms:
            cat = f"[{t.category}] " if t.category else ""
            note = f" ({t.notes})" if t.notes else ""
            lines.append(f"- {cat}{t.zh} => {t.th}{note}")

    if glossary.style_notes:
        lines.append(f"\n### แนวทางการแปลเพิ่มเติมของเรื่องนี้:\n{glossary.style_notes}")

    return "\n".join(lines) if lines else "(ยังไม่มีคลังศัพท์เฉพาะ ให้แปลชื่อและคำศัพท์ให้สม่ำเสมอตลอดทั้งชุด)"


# ------------------------------------------------------------------
# 1. Auto-Glossary Extraction Prompts
# ------------------------------------------------------------------

GLOSSARY_SYSTEM_PROMPT = """คุณคือหัวหน้าทีมแปลและกำกับบทพากย์อนิเมะจีน (Donghua / AI 漫剧) มืออาชีพ
หน้าที่ของคุณคืออ่านบทพูดภาษาจีนแล้วสกัด "คลังศัพท์ประจำเรื่อง (Glossary)" เพื่อใช้คุมความสม่ำเสมอตลอดทั้งเรื่อง

กฎการสกัด:
1. ชื่อตัวละคร (characters): ระบุชื่อจีน, คำทับศัพท์ไทยที่อ่านลื่นหูเป็นธรรมชาติ (เช่น 林夜 -> หลินเย่), เพศ (male/female/unknown), บทบาทสั้น ๆ, และแนวทางสรรพนามที่เหมาะสมกับแนวเรื่อง
2. คำศัพท์เฉพาะ (terms): สกัดเฉพาะคำสำคัญที่ต้องแปลให้ตรงกันทั้งเรื่อง เช่น ระดับพลัง (realm), ชื่อสกิล/อาวุธ (skill), สถานที่/สำนัก (location), สัตว์ประหลาด/ผี (monster), คำศัพท์ระบบ (system)
3. แก้คำที่อาจถอดเสียง ASR เพี้ยนตามบริบทหากเห็นชัดเจน
4. ไม่ต้องใส่คำศัพท์ทั่วไปที่ธรรมดาเกินไป เน้นเฉพาะคำสำคัญจริง ๆ
5. ตอบกลับเป็น **Strict JSON Object เท่านั้น** ห้ามมีคำอธิบายหรือข้อความอื่นนอก JSON

รูปแบบ JSON ที่บังคับ:
{
  "characters": [
    {"zh": "ชื่อจีน", "th": "ชื่อไทย", "gender": "male|female|unknown", "role": "บทบาท", "pronouns": "สรรพนามที่ใช้", "notes": "นิสัย/โทนเสียง"}
  ],
  "terms": [
    {"zh": "คำจีน", "th": "คำไทย", "category": "realm|skill|location|monster|system|term", "notes": "บริบทสั้น ๆ"}
  ],
  "style_notes": "สรุปโทนภาษาและระดับความสุภาพที่แนะนำสำหรับเรื่องนี้ 1-2 ประโยค"
}"""


def build_glossary_user_prompt(
    segments: list[SubtitleSegment],
    preset: GenrePreset,
) -> str:
    meta = get_preset_meta(preset)
    script_lines = "\n".join(f"[{s.id}] {s.zh}" for s in segments)
    return (
        f"แนวเรื่องที่เลือก: {meta['name']}\n"
        f"กฎสรรพนามประจำแนว: {meta['pronoun_rules']}\n"
        f"ตัวอย่างสแลง: {meta['slang_guide']}\n\n"
        f"กรุณาวิเคราะห์บทพูดภาษาจีนต่อไปนี้แล้วสกัด Glossary เป็น Strict JSON:\n\n"
        f"{script_lines}"
    )


# ------------------------------------------------------------------
# 2. Batch + Sliding Window Translation Prompts
# ------------------------------------------------------------------

def build_translation_system_prompt(
    preset: GenrePreset,
    glossary: GlossaryData,
) -> str:
    meta = get_preset_meta(preset)
    glossary_block = format_glossary_for_prompt(glossary)

    return f"""คุณคือนักแปลและคนเขียนบทพากย์ไทยระดับมืออาชีพสำหรับอนิเมะจีน 3D / AI 漫剧
เป้าหมายสูงสุดคือ **คำแปลภาษาไทยต้องเป็นธรรมชาติเหมือนคนไทยพูด/พากย์จริง ๆ ไม่แข็งเป็นหุ่นยนต์**

## แนวเรื่อง: {meta['name']}
### โทนภาษา:
{meta['tone']}

### กฎสรรพนามและระดับภาษา:
{meta['pronoun_rules']}

### คู่มือแปลสแลงจีนให้ตรงบริบท:
{meta['slang_guide']}

## กฎเหล็กในการแปล (ห้ามละเมิดเด็ดขาด):
1. **ห้ามแปลตรงตัวแบบ AI**: หลีกเลี่ยงสำนวนแปลแข็ง ๆ เช่น "มันคือ...", "เขาพูดว่า...", "คุณไม่สามารถ...", "ช่างน่าทึ่งจริง ๆ" ให้เรียบเรียงใหม่เป็นประโยคพูดภาษาไทยที่ลื่นไหล
2. **กระชับ เหมาะกับการพากย์ออกเสียง**: ตัดคำฟุ่มเฟือยออก ให้ความยาวใกล้เคียงจังหวะพูดจริง เพื่อไม่ให้เสียงพากย์ยาวเกินเวลาซับ
3. **แก้คำผิดจาก ASR อัตโนมัติ**: ต้นฉบับอาจมาจาก Whisper ซึ่งบางคำพ้องเสียงในภาษาจีนอาจเพี้ยน ให้เดาและแปลตามบริบทจริงของเรื่องและคลังศัพท์
4. **คุมความต่อเนื่องด้วย `prev_context`**: หากมี `prev_context` แนบมา ให้ใช้อ่านเพื่อคุมอารมณ์ สรรพนาม และประโยคที่เชื่อมกัน **ห้ามแปล `prev_context` ซ้ำลงในผลลัพธ์เด็ดขาด**
5. **ยึดคลังศัพท์อย่างเคร่งครัด**: ใช้ชื่อตัวละคร สกิล และคำศัพท์ตาม Glossary ด้านล่างให้ตรงกันทุกบรรทัด
6. **ระบุตัวละครผู้พูด (`speaker`) และอารมณ์ (`emotion`) ทุกบรรทัด**:
   - `speaker`: ใช้ชื่อไทยจาก Glossary (เช่น "หลินเย่") หรือ "ผู้บรรยาย" / "ระบบ" / "ตัวประกอบชาย" / "ตัวประกอบหญิง" ตามบริบท
   - `emotion`: เลือก 1 ค่าจาก `normal`, `angry`, `scared`, `whisper`, `excited`, `sad`, `sarcastic` เพื่อส่งต่อให้ระบบพากย์ไทยปรับน้ำเสียงตามอารมณ์จริง
7. **รูปแบบ Output (Strict JSON Array เท่านั้น)**:
   - ตอบกลับเป็น JSON Array เท่านั้น: `[{{"id": 1, "speaker": "ชื่อผู้พูด", "emotion": "normal", "th": "คำแปลไทย"}}, ...]`
   - จำนวนสมาชิกและค่า `id` ต้องตรงกับรายการ `lines_to_translate` **ครบทุกบรรทัด ห้ามข้าม ห้ามรวมบรรทัด ห้ามเพิ่มบรรทัด**
   - ห้ามใส่ Markdown explanation หรือข้อความใด ๆ นอกเหนือจาก JSON Array

## คลังศัพท์ประจำเรื่อง (Glossary):
{glossary_block}"""


def build_translation_user_prompt(
    batch: list[SubtitleSegment],
    prev_context: list[SubtitleSegment],
    retry_hint: str = "",
) -> str:
    payload: dict[str, Any] = {
        "prev_context_DO_NOT_TRANSLATE": [
            {"id": s.id, "speaker": s.speaker, "emotion": s.emotion, "zh": s.zh, "th": s.th}
            for s in prev_context
        ],
        "lines_to_translate": [
            {"id": s.id, "zh": s.zh} for s in batch
        ],
    }
    prompt = (
        "แปลเฉพาะรายการใน `lines_to_translate` เป็นภาษาไทยธรรมชาติสำหรับพากย์เสียง พร้อมระบุ speaker และ emotion "
        f"(ต้องคืนค่า JSON Array ครบทั้ง {len(batch)} รายการ ตาม id เดิมเป๊ะ ๆ):\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    if retry_hint:
        prompt += f"\n\n[คำเตือนจากการลองครั้งก่อน - กรุณาแก้ไขให้ถูกต้อง]: {retry_hint}"
    return prompt


# ------------------------------------------------------------------
# 3. Single-Line AI Refine Prompt
# ------------------------------------------------------------------

def build_refine_prompts(
    target: SubtitleSegment,
    before: list[SubtitleSegment],
    after: list[SubtitleSegment],
    preset: GenrePreset,
    glossary: GlossaryData,
    instruction: str = "",
) -> tuple[str, str]:
    meta = get_preset_meta(preset)
    glossary_block = format_glossary_for_prompt(glossary)

    system_prompt = (
        f"คุณคือผู้กำกับบทพากย์ไทยมืออาชีพสำหรับอนิเมะจีนแนว {meta['name']}\n"
        "หน้าที่ของคุณคือเกลาคำแปลภาษาไทยของ 'บรรทัดเป้าหมาย' เพียง 1 บรรทัดให้เป็นธรรมชาติ กระชับ พูดลื่นปาก "
        "และต่อเนื่องกับบริบทก่อนหน้า/ถัดไป\n\n"
        f"{meta['pronoun_rules']}\n\n"
        f"{glossary_block}\n\n"
        'ตอบกลับเป็น Strict JSON Object เท่านั้น: {"id": <int>, "th": "<คำแปลไทยที่เกลาแล้ว>"}'
    )

    payload = {
        "context_before": [{"id": s.id, "zh": s.zh, "th": s.th} for s in before],
        "target_line": {"id": target.id, "zh": target.zh, "current_th": target.th},
        "context_after": [{"id": s.id, "zh": s.zh, "th": s.th} for s in after],
        "user_instruction": instruction.strip() or "เกลาให้เป็นภาษาพูดไทยที่เป็นธรรมชาติและเหมาะกับการพากย์มากขึ้น",
    }
    user_prompt = json.dumps(payload, ensure_ascii=False, indent=2)
    return system_prompt, user_prompt
