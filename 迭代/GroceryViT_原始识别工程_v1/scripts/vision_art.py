"""Original vector produce and carton drawings, keyed by official indices."""

import json, sys, math
from xml.etree import ElementTree
from model_registry.service import BASE, labels

art = BASE / "frontend/public/art"
ch = "苹果 牛油果 香蕉 猕猴桃 柠檬 青柠 芒果 瓜类 油桃 橙子 木瓜 百香果 桃子 梨 菠萝 李子 石榴 红西柚 温州蜜柑 果汁 牛奶 燕麦酸奶 燕麦奶 酸奶油 酸牛奶 大豆酸奶 豆奶 酸奶 芦笋 茄子 卷心菜 胡萝卜 黄瓜 大蒜 生姜 大葱 蘑菇 洋葱 甜椒 马铃薯类 甜菜根 番茄 西葫芦".split()
zh = "金冠苹果 澳洲青苹果 粉红佳人苹果 红蛇果 皇家嘎啦苹果 牛油果 香蕉 猕猴桃 柠檬 青柠 芒果 哈密瓜 加利亚甜瓜 蜜瓜 西瓜 油桃 橙子 木瓜 百香果 水蜜桃 安茹梨 康佛伦斯梨 凯撒梨 菠萝 李子 石榴 红西柚 温州蜜柑".split()
for brand, names in [
    ("Bravo", "苹果汁 橙汁"),
    ("God Morgon", "苹果汁 橙汁 橙与红西柚汁 红西柚汁"),
    ("Tropicana", "苹果汁 金西柚汁 柔滑果汁 晨间柑橘汁"),
    ("Arla", "有机中脂牛奶 乳糖系列中脂牛奶 中脂牛奶 标准牛奶"),
    ("Garant", "有机中脂牛奶 有机标准牛奶"),
    ("Oatly", "原味燕麦酸奶 燕麦奶"),
    ("Arla", "有机酸奶油 酸奶油 酸牛奶"),
    ("Alpro", "蓝莓大豆酸奶 香草大豆酸奶 鲜豆奶 常温豆奶"),
    ("Arla", "温和香草酸奶 原味温和低脂酸奶 原味酸奶"),
    ("Valio", "香草酸奶"),
    ("Yoggi", "草莓酸奶 香草酸奶"),
]:
    zh.extend(brand + " " + x for x in names.split())
zh += "芦笋 茄子 卷心菜 胡萝卜 黄瓜 大蒜 生姜 大葱 褐帽蘑菇 黄洋葱 青甜椒 橙甜椒 红甜椒 黄甜椒 粉质马铃薯 紧实马铃薯 红薯 甜菜根 牛排番茄 普通番茄 串番茄 西葫芦".split()
ink = "#273329"
leaf = "#7caa68"
cream = "#fff0c7"
red = "#da7059"
yellow = "#ebbd57"
colors = ["#c8c457", "#98b966", "#e38982", "#bd5145", "#d5724d"]
palette = (
    [
        red,
        "#6e9750",
        yellow,
        "#9ba952",
        "#f1cc5d",
        "#acc159",
        "#e6a349",
        "#8fba70",
        "#df8660",
        "#e79a48",
        "#f1a24c",
        "#946078",
        "#f1a188",
        "#b7c461",
        "#daac4e",
        "#956c94",
        "#bd5052",
        "#ee8a69",
        "#e79742",
    ]
    + [
        "#dfa35d",
        "#83a998",
        "#afb786",
        "#c79c77",
        "#8ba3ac",
        "#e3957d",
        "#8486ad",
        "#afbc71",
        "#ce7583",
    ]
    + [
        "#8fb46e",
        "#776086",
        "#9aba71",
        "#ec8841",
        "#79a769",
        "#f2dfb8",
        "#dcb171",
        "#87aa6a",
        "#b5825f",
        "#dfa35d",
        "#be6352",
        "#c79660",
        "#a25269",
        "#dc6651",
        "#98b65d",
    ]
)


def path(d, c="none", w=3):
    return f'<path d="{d}" fill="{c}" stroke-width="{w}"/>'


def oval(x, y, r, h, c, w=0):
    return (
        f'<ellipse cx="{x}" cy="{y}" rx="{r}" ry="{h}" fill="{c}" stroke-width="{w}"/>'
    )


def box(x, y, w, h, r, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'


def face(x, y, k=1):
    return (
        f'<g transform="translate({x} {y}) scale({k})">'
        + oval(-16, 0, 3, 4, ink)
        + oval(16, 0, 3, 4, ink)
        + path("M-6 4Q0 12 6 4", "none", 2.7)
        + oval(-23, 6, 5, 2.7, "#ef9a7d")
        + oval(23, 6, 5, 2.7, "#ef9a7d")
        + "</g>"
    )


sprig = path("M81 50Q81 30 68 20", "#825b37", 6) + path(
    "M81 36Q82 11 117 16Q112 39 81 36Z", leaf
)
crown = path("M76 48L53 32L74 37L80 15L86 36L110 29L94 47L109 56L83 50L57 58Z", leaf)
shine = path("M46 71Q48 62 57 59", "none", 6).replace(
    "<path", '<path stroke="#fff5cb" opacity=".75"'
)


def draw(g, i):
    c = palette[g]
    c = {
        11: "#dc9f64",
        12: "#baca63",
        13: "#d5da91",
        20: "#b8c573",
        21: "#91af64",
        22: "#bc925b",
        73: "#ca9b6d",
        74: "#d4b776",
        77: "#c15144",
        78: "#e77054",
        79: "#c96346",
    }.get(i, c)
    x, y, s = 80, 91, 1
    if g == 0:
        c = colors[i] if i >= 0 else red
        b = (
            sprig
            + path(
                "M80 47C30 18 8 82 49 133Q60 144 80 137Q103 146 115 130C149 72 120 24 80 47Z",
                c,
            )
            + shine
        )
    elif g in [1, 10, 13, 29]:
        b = sprig + path(
            "M80 32C51 29 59 63 36 91C9 155 148 160 124 91C103 57 110 29 80 32Z", c
        )
        if g == 1:
            b += path(
                "M80 39C61 37 62 68 45 92C22 146 138 149 115 92C98 65 100 38 80 39Z",
                "#d6da82",
                1,
            ) + oval(80, 106, 26, 25, "#b5744b", 3)
            y, s = 77, 0.68
        elif g == 29:
            b += crown
        elif g == 10:
            b += oval(80, 107, 19, 20, "#8e5438", 2)
            y, s = 73, 0.68
    elif g == 2:
        b = (
            path("M112 19L128 24C126 94 78 144 18 115L14 105Q110 96 112 19Z", "#c59948")
            + path(
                "M110 21L124 25L121 41C144 112 73 158 23 122L20 113C82 111 108 79 110 21Z",
                "#f5cf61",
            )
            + path("M33 124Q92 134 114 72", "none", 2)
            + path("M110 22L111 14L126 17L124 26Z", "#875333")
        )
        x, y, s = 94, 99, 0.62
    elif g in (3, 17, 11):
        b = (
            oval(80, 84, 57, 56, "#ac8156" if g == 3 else c, 3)
            + oval(80, 84, 49, 48, cream, 2)
            + oval(80, 84, 43, 42, c)
        )
        for a in range(12):
            u, v = math.cos(a * math.pi / 6), math.sin(a * math.pi / 6)
            b += (
                oval(80 + u * 36, 84 + v * 35, 1.8, 3, ink)
                if g != 17
                else path(
                    f"M{80 + u * 29} {84 + v * 29}l{u * 14} {v * 14}", "none", 2
                ).replace("<path", '<path stroke="#fff0c7"')
            )
        y, s = 82, 0.82
    elif g in (4, 5, 6, 15, 39):
        if g == 39 and i == 75:
            c = "#ad6363"
        b = (
            '<g transform="rotate(32 80 80)">'
            + path(
                "M72 29Q80 13 89 29C139 43 130 117 90 133Q80 148 70 132C21 113 29 41 72 29Z",
                c,
            )
            + shine
        )
        if g == 39:
            b += oval(64, 105, 4, 2, ink) + oval(92, 53, 4, 2, ink)
        b += "</g>"
        y = 82
    elif g in (7, 30):
        b = oval(80, 85, 57, 55, "#7dad62" if i == 14 else c, 3)
        if g == 30:
            b += path("M25 70Q91 81 93 138Q33 145 25 70Z", leaf) + path(
                "M134 59Q129 136 71 140Q66 92 134 59Z", "#afcd85"
            )
        else:
            b += path("M65 35Q20 88 65 134M96 35Q138 88 96 134", "none", 4)
    elif g == 14:
        b = (
            path("M60 59L41 18L70 33L80 6L91 34L122 17L104 62Z", leaf)
            + box(34, 46, 92, 98, 39, c)
            + path("M44 72l14 9 15-9 16 9 16-9M53 119l14 9 15-9 13 9 17-10", "none", 2)
        )
        y = 96
    elif 19 <= g <= 27:
        j = max(i, 0)
        accent = [c, "#cf8156", "#85a993", "#a297bd", "#dc9786", "#d7b454"][j % 6]
        if 34 <= i <= 37:
            accent = ["#a4b861", "#da9655", "#d29684", "#ecad55"][i - 34]
        if g in (21, 23, 25, 27):
            b = (
                path("M30 47H130L118 132Q80 147 42 132Z", cream)
                + box(22, 35, 116, 18, 8, accent)
                + path("M38 101Q82 115 122 101L118 132Q80 147 42 132Z", c)
                + oval(80, 122, 10, 7, cream)
            )
            y = 76
        else:
            b = (
                path("M33 48L53 20H112L130 48V130L107 142H33Z", cream)
                + path("M33 48H107L112 20H53Z", accent)
                + path("M107 48H130V130L107 142Z", "#d2cdac")
                + box(50, 14, 64, 9, 3, cream)
                + path("M34 100Q57 85 79 102Q95 112 107 99V141H34Z", c)
                + oval(72, 120, 13, 12, cream, 2)
                + path("M72 111L78 117L72 129L66 117Z", accent, 1)
            )
            x, y = 70, 73
    elif g in (28, 31, 32, 35, 42):
        b = '<g transform="rotate(24 80 80)">'
        if g == 31:
            b += (
                path("M73 56Q22 4 74 30Q85 -13 91 31Q130 4 93 57Z", leaf)
                + path("M42 61C38 36 120 36 117 61Q112 105 84 149Q76 156 68 139Z", c)
                + path("M49 70L62 69M99 103L88 103M68 121H79", "none", 2)
            )
        elif g in (28, 35):
            for a in [48, 74, 100]:
                b += box(a, 37, 20, 104, 9, cream if g == 35 else c) + path(
                    f"M{a} 51q-5 -21 10 -39q18 24 10 39Z", leaf
                )
        else:
            b += box(54, 17, 52, 128, 24, c) + path(
                "M70 44L68 62M86 98L85 125", "none", 2
            )
        b += "</g>"
        y, s = 84, 0.72
    elif g in (33, 37):
        b = path(
            "M71 21L89 21C74 57 141 50 133 106C128 153 30 151 27 106C20 54 79 57 71 21Z",
            c,
        ) + path("M70 52Q26 92 63 135M91 52Q134 97 99 136", "none", 2)
        y = 94
    elif g == 34:
        b = path(
            "M25 121Q3 102 36 81Q14 38 49 40L67 61L91 38Q84 10 111 21Q137 27 121 62Q155 75 125 100L96 94L74 119Q80 155 47 137Z",
            c,
        )
        y, s = 90, 0.82
    elif g == 36:
        b = (
            path("M58 66L100 66Q106 99 119 122C113 153 42 151 41 122Z", cream)
            + path("M16 79C24 5 132 4 144 79Q149 105 80 97Q12 103 16 79Z", c)
            + oval(58, 52, 11, 7, cream)
            + oval(94, 41, 8, 5, cream)
            + oval(112, 68, 6, 5, cream)
        )
        y, s = 116, 0.81
    elif g == 38:
        c = {69: leaf, 70: "#ea9348", 71: red, 72: yellow}.get(i, c)
        b = (
            sprig
            + path(
                "M25 71Q24 30 62 44Q77 30 95 44Q142 35 135 84L122 126Q115 145 96 134Q75 148 63 134Q37 146 32 112Z",
                c,
            )
            + path("M56 51L57 69M100 113L96 134", "none", 2)
            + shine
        )
    else:
        b = sprig + oval(80, 87, 57, 52, c, 3) + shine
        if g in (16, 40, 41):
            b += crown
        if g in (8, 12):
            b += path("M80 39Q101 60 84 72", "none", 2)
        if i == 79:
            b += oval(127, 119, 19, 19, red, 3)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" stroke="{ink}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">{b}{face(x, y, s)}</svg>'


def main(check):
    data = {}
    for key, names, short in [("categories", ch, "coarse"), ("products", zh, "fine")]:
        entries = []
        for v, name in zip(labels[short + "_classes"], names, strict=True):
            i = v[short + "_idx"]
            g = v["coarse_idx"]
            entry = dict(id=i, name=name, en=v[short + "_name"])
            if key == "products":
                entry["parent"] = g
            entries.append(entry)
            file = art / f"{short}{i}.svg"
            svg = draw(g, i if key == "products" else -1)
            if not check:
                file.write_text(svg, encoding="utf8")
            assert file.read_text(encoding="utf8") == svg
            ElementTree.parse(file)
        data[key] = entries
    assert len({(art / f"fine{i}.svg").read_bytes() for i in range(81)}) == 81
    data["art"] = {
        k: [f"/art/{k}{i}.svg" for i in range(n)]
        for k, n in [("fine", 81), ("coarse", 43)]
    }
    path = BASE / "model_registry/catalog.json"
    if not check:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    assert json.loads(path.read_text(encoding="utf8")) == data
    print("OK 43 parent and 81 fine SVG mappings")


if __name__ == "__main__":
    main("--check" in sys.argv)
