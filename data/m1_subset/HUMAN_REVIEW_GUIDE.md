# review_sample.csv 人工标注规则（human_label 填写指南）

## 一句话主线

读完 premise1（P1）和 premise2（P2）后问自己：

> **这两句话合起来，能不能推出一句"非废话"的新结论？** 能 → `valid`；不能 → `nve`。

结论必须同时满足两点（对应论文 2.1.1 节的两个标准）：
1. **用到双方**——结论的信息同时来自 P1 和 P2，不是只复述其中一句；
2. **不矛盾、不虚假**——P1、P2 及推出的结论在常识/科学事实上都成立。

## 直接判 nve 的三个否决条件（命中任意一个就填 nve）

| 条件 | 说明 | 示例 |
|---|---|---|
| **矛盾** | P1 和 P2 互相打架（含"not"翻转了事实） | P1: clear glass is transparent / P2: clear glass is **not** transparent |
| **虚假断言** | 某条前提本身就是假的或反常识（negation 常这样） | P2: wood is **not** a kind of biomass（木头明明就是生物质） |
| **无语义关联 /  nonsense** | 两句话主题不搭，或替换后产生胡言乱语 | P1: mica is soft / P2: biotite has a nonmetallic luster（主语不同、无链）；P2: "table diplomacy is a kind of salt"（胡话） |

## valid 的三种常见形态（见到即可填 valid）

| 形态 | 说明 | 示例 |
|---|---|---|
| **链式**（三段论） | P1 说 M 是 X，P2 说 Y 是 M → 推出"Y 是 X" | P1: wax is an electrical insulator / P2: a wax crayon is made of wax → 蜡笔是电绝缘体 |
| **合并陈述** | 两条前提同一主题，可合成一句用到双方的话 | P1: bone is hard / P2: a bone is a part of a body → "骨头是身体中坚硬的组成部分" |
| **平行/同义复述** | 两条说的是同一件事的不同表述（synonym/paraphrase 组常见） | P1: pure water is 7 in pH... / P2: pure water is neutral; 7 in pH → 同一事实 |

## 各变换组的快速预期（帮你提速，但每条仍以语义判定为准）

- **Origin**：绝大多数 valid（基准对本来就是按中间词配好的），个别主题不搭的判 nve。
- **Synonym / Hypernym / Hyponym / Paraphrase**：替换保持语义 → valid；替换产生胡话（如 "chemical happening"、"a X-raying is a kind of mammal"）→ nve。
- **Negation**：几乎全是 nve（P2 被插入 "not" 后变成假句）。唯一例外：否定落点恰好仍是真话（如 "a flower is not a kind of plant"——花确实不是植物，而是植物的一部分）→ 此时若两前提能合并则 valid。
- **DoubleNegation**：双否定本意是保持含义，但本数据里多数退化成单重否定 → 参照 Negation 判。个别真双否定（含义不变）→ valid。

## 实操小贴士

1. **按字面读，不要替它改错**：P2 里出现 "George Sand dunes"（人名被当沙子）这种，直接 nve，不要脑补成 "sand dunes"。
2. **分号等于"或"**："mass; weight" 是 WorldTree 的原始写法，表示两个词任选，不影响判断。
3. **语法小瑕疵放宽**："a a cactus spine" 这种笔误不影响语义时，按内容判（但 "an physical entity" 这种替换产物往往伴随胡话，多半 nve）。
4. **别被 draft_label 带偏**：先看 P1/P2 自己下判断，再和草稿对——你就是抽查草稿的"评审"，不是抄草稿的。
5. 拿不准的条：在 `comments` 列写一句你的疑问即可，我会重点复核。

## 复述对的判定边界（重要，务必先读）

对"两条前提说的是同一件事"的对（如 "pure water is 7 in pH..." vs "pure water is neutral; 7 in pH"），论文 2.1.1 的 "jointly derived from both premises" 有两种读法：

- **综合规则（草稿采用）**：存在一句真话综合了双方内容 → valid（即使内容冗余）。
- **严格规则**：结论必须每条前提都不可缺少 → 复述对判 nve。

草稿用综合规则，理由：① 与 valid entailment 的逻辑定义一致（蕴含不要求前提不可或缺）；② 与原始数据集标注行为一致（WorldTree 大量近义重复行都写了合并句结论）；③ 严格规则会让"无关但都为真"的对（如 mica/biotite）也变成 valid——因为任一前提本身就是前提集合的蕴含——使 NVE 退化到只剩矛盾对，毁掉 benchmark 的区分度。

**你若不认可此规则**：把这类条目标 nve 并在 comments 注明"复述对"即可；合并时我会识别该系统性分歧并全局统一重判所有同类条目（不止这 64 条），确保 600 条规则一致。

## 一致率怎么算

你填完后我会逐条对比 human_label 和 draft_label：一致率 = 相同条数 / 64。一致率 ≥ 85% 就把你的判定合并进最终标注文件；发现系统性分歧的类型（比如某组全错），就只重标该组。
