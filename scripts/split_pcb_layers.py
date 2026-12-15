"""在当前目录运行：python split_pcb_layers.py

依赖：python -m pip install pillow numpy opencv-python
输入优先 front.jpg、back.jpg，也接受同名 .jpeg。所有坐标均为成品正视图，
原点在左上角，背面不预镜像。PNG 中的金层表示开窗图案，尚需在 EDA 配铜。
"""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


CONFIG = {
    "size": (1530, 2720),
    "anchor_px": 6,  # 原尺寸沉金 PNG 四角的对位方块，不计入图案面积
    "board_mm": (56.0, 99.0),
    "eda_px_per_mm": 30,  # 另存等比例导入版，两个方向均为 762 DPI
    "output": "output",
    "paired_output": "output2",
    "locked_mm": (56.0, 98.824),
    "extensions": (".jpg", ".jpeg"),
    "preview_opacity": 0.5,
    "jpeg": {"max_bytes": 2_000_000, "quality": 98, "min_quality": 90,
             "subsampling": 0},  # 4:4:4，保留细彩线，按文件大小选择最高可用品质
    "min_area": 16,             # 8 邻域面积（像素），保留窄而长的笔画
    "close_size": 3,            # 十字核直径，1 关闭；避免用大方核粘连相邻笔画
    # 色域均为闭区间。每项为 (HSV下限, HSV上限, Lab下限, Lab上限)。
    # 使用 OpenCV 8 位编码：H 为 0..179，a、b 的中性值为 128。
    "colors": {
        "ink": ((4, 29, 50), (31, 220, 195), (40, 125, 133), (175, 165, 185)),
        "trim": ((1, 14, 75), (34, 195, 215), (55, 122, 129), (195, 162, 175)),
        # 深蓝底上的金线在 JPEG 色度抽样后有部分偏紫，依靠 Lab 的 b 值分离。
        "scroll": ((0, 4, 95), (179, 171, 207), (93, 120, 124), (187, 157, 165)),
        "edge": ((1, 17, 61), (32, 203, 192), (52, 122, 131), (169, 158, 165)),
        "detail": ((0, 0, 38), (179, 230, 214), (40, 122, 126), (172, 160, 174)),
        "ring": ((7, 32, 95), (33, 170, 255), (60, 123, 137), (242, 160, 185)),
        "rune": ((6, 18, 178), (36, 145, 255), (167, 120, 133), (255, 158, 180)),
        "back_gold": ((2, 11, 143), (40, 189, 255), (140, 115, 129), (255, 158, 182)),
        "back_pearl": ((0, 0, 212), (179, 57, 255), (209, 112, 114), (255, 151, 165)),
        "tree": ((6, 15, 184), (36, 159, 255), (156, 116, 134), (255, 155, 182)),
    },
    # 坐标以对齐后画布为准。矩形 (左, 上, 右, 下)，不含右、下边界。
    "front": {
        # 光环和星点偏白，不适用棕色描线的阈值。以局部亮度差保留细长的射线尖端。
        "halo": {
            "roi": (280, 315, 1240, 859),
            "disk": (763.5, 786, 468),
            "tophat_size": 27,
            "min_contrast": 18,
            "ray_L_b": (148, 108),    # OpenCV Lab 的 L、b 下限
            "pale_L_b": (193, 127),
            # 按原画的遮挡关系裁掉头纱、头饰和人物白边，保留露出的弧段。
            "foreground": [
                (280, 813), (365, 813), (380, 766), (450, 760), (473, 763),
                (475, 776), (496, 776), (506, 766), (537, 731), (579, 664),
                (612, 631), (842, 626), (948, 670), (978, 708), (1015, 815),
                (1021, 835), (1058, 851), (1174, 858), (1238, 858),
                (1238, 882), (280, 882),
            ],
        },
        # (中心 x, 中心 y, 搜索半径)，圆内按亮度提取原图星芒及星点。
        "stars": [(526, 439, 19), (312, 781, 15), (1180, 817, 13),
                  (444, 2478, 38), (1026, 2432, 19), (1125, 2450, 19),
                  (388, 2432, 8), (1084, 2517, 8)],
        "star_min_L": 186,
        "contrast_kernel": 17,   # 用局部亮度差分离深色细描边与大块阴影
        "min_contrast": 13,
        "trim_rects": [(0, 0, 1530, 811), (0, 0, 42, 2720),
                       (1488, 0, 1530, 2720), (0, 2350, 1530, 2720)],
        "scroll_corners": [
            [(76, 86), (646, 86), (646, 130), (510, 183), (361, 201),
             (216, 406), (117, 513), (115, 640), (76, 640)],
            [(887, 86), (1450, 86), (1450, 640), (1412, 640), (1412, 514),
             (1312, 401), (1169, 201), (1019, 183), (887, 130)],
        ],
        # 每项为 (中心 x, 中心 y, 外圈内半径, 外圈外半径, 内细环内半径, 外半径)
        "medallions": [(233, 537, 99, 120, 88, 95),
                       (450, 289, 99, 120, 88, 95),
                       (763, 194, 99, 120, 88, 95),
                       (1079, 289, 99, 120, 88, 95),
                       (1297, 537, 99, 120, 88, 95)],
        "eye_cap": [(653, 157), (678, 95), (714, 68), (765, 60),
                    (815, 68), (845, 98), (874, 157), (852, 145),
                    (820, 105), (765, 90), (705, 106), (673, 144)],
        "frame_gap_rect": (1190, 70, 1250, 81),
        "frame_close_px": 15,  # 内边框被原图星点打断的单处横线
        "rune_rect": (570, 2399, 962, 2554),
        # 走廊限制选色范围，不向原图上画线。用于保留花纹旁的主轮廓。
        "edge_band_px": 13,
        "edge_paths": [
            [(34, 64), (34, 849)], [(1495, 64), (1495, 1146)],
            [(34, 845), (154, 833), (240, 830), (351, 833), (396, 822)],
            [(449, 793), (503, 788)], [(350, 1000), (414, 911), (473, 837)],
            [(394, 823), (389, 801), (396, 786), (407, 781), (428, 785), (452, 783)],
            [(993, 864), (1085, 985), (1105, 997)],
            [(1066, 1103), (1138, 1189)],
            [(1116, 890), (1169, 921), (1192, 929), (1187, 941), (1225, 955),
             (1267, 984), (1309, 1006), (1328, 1028), (1340, 1062), (1337, 1098),
             (1331, 1111), (1493, 1146)],
            [(382, 1109), (336, 1121), (272, 1134), (216, 1146),
             (170, 1138), (110, 1095), (72, 1074), (35, 1028)],
            [(35, 1849), (74, 1822), (110, 1776), (174, 1672), (213, 1596)],
            [(1244, 1729), (1233, 1814), (1214, 1861), (1196, 1879)],
            [(1197, 1879), (1232, 1926), (1261, 1938), (1295, 1929),
             (1325, 1890), (1375, 1892), (1419, 1866), (1444, 1817),
             (1441, 1780), (1477, 1767), (1493, 1747)],
        ],
        # 蓝色标注对回原图的区域。沿衣物边缘、指尖等限定选色，不依赖临时截图。
        "detail_band_px": 6,
        "detail_paths": [
            # 肩部蕾丝外轮廓
            [(640, 1018), (626, 1021), (619, 1026), (610, 1039), (607, 1049),
             (598, 1056), (590, 1066), (582, 1081), (582, 1088), (576, 1095),
             (576, 1108), (567, 1111)],
            # 上臂与衣襟之间的花边外缘
            [(726, 1200), (737, 1203), (738, 1213), (750, 1229), (748, 1237),
             (750, 1243), (746, 1252), (746, 1263), (738, 1267), (732, 1276),
             (732, 1287), (727, 1294), (727, 1307), (728, 1310), (715, 1315),
             (705, 1323), (701, 1331), (698, 1341), (701, 1348), (694, 1357),
             (694, 1364), (691, 1372), (695, 1379), (694, 1389), (699, 1403)],
            # 手套的两处指尖
            [(534, 1321), (530, 1343), (527, 1354), (524, 1359), (518, 1359),
             (510, 1352), (505, 1343), (509, 1370), (509, 1389), (506, 1397),
             (500, 1399), (494, 1396), (483, 1382)],
            # 手下方的头纱轮廓
            [(314, 1351), (324, 1362), (338, 1372), (351, 1378), (366, 1381),
             (375, 1392), (385, 1399), (397, 1403), (410, 1402), (420, 1399),
             (427, 1394), (428, 1409), (432, 1425), (439, 1441), (451, 1456),
             (465, 1466), (479, 1471), (494, 1471), (506, 1468), (513, 1465),
             (520, 1486), (527, 1500), (539, 1515), (551, 1526)],
            # 左腰及右侧衣身边缘
            [(642, 1416), (633, 1442), (626, 1468)],
            [(939, 1445), (942, 1476), (943, 1501), (944, 1526), (949, 1553)],
        ],
        # 隔开头纱花纹、衣服蕾丝和人物后方的阴影。仅正面使用。
        "exclude": [
            [(39, 851), (47, 851), (47, 1849), (39, 1857)],
            [(1484, 1142), (1490, 1142), (1490, 1760), (1484, 1760)],
            [(39, 1285), (201, 1355), (226, 1450), (211, 1583), (129, 1750),
             (39, 1853)],
            [(384, 1036), (453, 1010), (472, 1013), (421, 1056), (377, 1093)],
            [(1145, 1185), (1196, 1120), (1223, 1127), (1164, 1195)],
            [(1389, 1400), (1430, 1356), (1460, 1404), (1434, 1420), (1391, 1411)],
            [(229, 1586), (320, 1374), (323, 1525), (327, 1612)],
            [(1232, 1984), (1240, 1950), (1320, 1905), (1400, 1870),
             (1399, 2020), (1294, 2045)],
            [(1374, 1558), (1489, 1329), (1491, 1715), (1442, 1790), (1382, 1860)],
            [(1267, 1151), (1462, 1172), (1429, 1298), (1349, 1287)],
            [(1062, 936), (1113, 892), (1199, 959), (1270, 1011),
             (1206, 1042), (1150, 1032), (1092, 998)],
            [(1271, 1005), (1318, 1029), (1330, 1077), (1315, 1111), (1254, 1087)],
            [(1278, 1728), (1330, 1500), (1400, 1500), (1420, 1737)],
            [(404, 908), (454, 836), (469, 872), (450, 914), (473, 978),
             (443, 1040), (415, 1002)],
            [(41, 867), (201, 866), (244, 1010), (312, 1046), (358, 1030),
             (353, 972), (415, 900), (465, 974), (433, 1058), (394, 1085),
             (370, 1121), (320, 1130), (252, 1157), (151, 1149), (40, 1065)],
            [(389, 774), (467, 775), (443, 860), (403, 845)],
            [(39, 1104), (87, 1134), (95, 1212), (151, 1212), (145, 1279),
             (98, 1300), (108, 1344), (179, 1370), (199, 1481), (227, 1539),
             (195, 1624), (115, 1787), (39, 1861)],
            [(1071, 941), (1115, 894), (1222, 938), (1306, 993), (1352, 1079),
             (1335, 1107), (1281, 1073), (1267, 1028), (1187, 1038)],
            [(1263, 1074), (1295, 1089), (1340, 1118), (1414, 1130), (1488, 1151),
             (1488, 1295), (1345, 1259), (1291, 1206)],
            [(1095, 1192), (1174, 1163), (1229, 1133), (1269, 1186),
             (1209, 1242), (1169, 1327), (1129, 1303)],
            [(1487, 1266), (1440, 1318), (1380, 1576), (1306, 1653),
             (1238, 1720), (1213, 1883), (1243, 1958), (1362, 1927),
             (1451, 1856), (1487, 1670)],
            [(321, 1340), (397, 1347), (478, 1405), (541, 1324), (636, 1439),
             (603, 1525), (536, 1515), (428, 1486), (385, 1544), (319, 1528)],
            [(565, 1091), (620, 1020), (693, 1009), (768, 1064), (874, 1219),
             (800, 1206), (739, 1315), (771, 1474), (721, 1460), (687, 1374),
             (743, 1232), (710, 1153), (665, 1123), (623, 1191), (604, 1123)],
            [(904, 1390), (943, 1471), (945, 1560), (980, 1667), (907, 1662),
             (818, 1587), (849, 1518)],
            [(1109, 1317), (1198, 1433), (1203, 1567), (1128, 1614),
             (1095, 1687), (1054, 1640)],
        ],
    },
    "back": {
        "tree_circle": (765, 896, 420),
        # 原画大圆框略扁且上宽下窄。指定内椭圆及各高度的外缘偏移（像素）。
        "large_frame": {
            "inner": (764.35, 889.26, 543.55, 581.47),
            "outer_offsets": [(216, 90), (320, 93), (580, 94), (625, 69),
                              (775, 69), (1030, 67), (1539, 66)],
            "stroke_px": 6,
            # 按离中轴的距离插值得到侧翼遮挡边界
            "wing_top": [(510, 753), (548, 764), (600, 775)],
            "wing_bottom": [(510, 1024), (537, 1033), (564, 1040)],
            "pillar_x": (204, 1325),
            "star_rects": [(729, 210, 801, 259), (728, 1496, 802, 1543)],
        },
        "exclude_rects": [(604, 2515, 926, 2575)],  # Wish You Happy
    },
}


def source_path(side):
    for ext in CONFIG["extensions"]:
        path = Path(side + ext)
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到 {side}.jpg 或 {side}.jpeg，当前目录为 {Path.cwd()}")


def read_aligned(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    if rgb.size != CONFIG["size"]:
        # fit 用浮点裁切框一次重采样，不填边、不做非等比拉伸。
        rgb = ImageOps.fit(rgb, CONFIG["size"], method=Image.Resampling.LANCZOS,
                           centering=(0.5, 0.5))
    return np.asarray(rgb)


def rects(shape, boxes):
    mask = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def polygons(shape, contours):
    mask = np.zeros(shape, dtype=np.uint8)
    # 分别填充，重叠区也应屏蔽，不能用奇偶填充规则挖洞。
    for points in contours:
        cv.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 1)
    return mask.astype(bool)


def color_range(hsv, lab, name):
    h0, h1, l0, l1 = CONFIG["colors"][name]
    return (cv.inRange(hsv, h0, h1) & cv.inRange(lab, l0, l1)) > 0


def front_lights(lab, cfg):
    """从正面原图分离光环双弧、长短射线及两处星饰。"""
    halo = cfg["halo"]
    x0, y0, x1, y1 = halo["roi"]
    patch = lab[y0:y1, x0:x1]
    light, b = patch[:, :, 0], patch[:, :, 2]
    n = halo["tophat_size"]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))
    local = cv.morphologyEx(light, cv.MORPH_TOPHAT, kernel)
    ray_l, ray_b = halo["ray_L_b"]
    pale_l, pale_b = halo["pale_L_b"]
    rays = (light > ray_l) & (b >= ray_b) & (local >= halo["min_contrast"])
    pale = (light > pale_l) & (b > pale_b)

    cx, cy, radius = halo["disk"]
    y, x = np.ogrid[y0:y1, x0:x1]
    sky = (x - cx)**2 + (y - cy)**2 <= radius**2
    silhouette = np.asarray(halo["foreground"], np.int32) - (x0, y0)
    sky &= ~polygons(light.shape, [silhouette])

    stars = np.zeros(lab.shape[:2], np.uint8)
    for sx, sy, r in cfg["stars"]:
        cv.circle(stars, (sx, sy), r, 1, cv.FILLED)
    result = (stars > 0) & (lab[:, :, 0] >= cfg["star_min_L"])
    result[y0:y1, x0:x1] |= sky & (rays | pale)
    return result


def front_mask(hsv, lab):
    cfg = CONFIG["front"]
    shape = hsv.shape[:2]
    n = cfg["contrast_kernel"]
    contrast = cv.morphologyEx(lab[:, :, 0], cv.MORPH_BLACKHAT,
                               cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n)))
    ink = color_range(hsv, lab, "ink")
    trim = color_range(hsv, lab, "trim") & rects(shape, cfg["trim_rects"])
    result = (ink | trim) & (contrast >= cfg["min_contrast"])

    # 徽章的浅金圈与小熊的填色接近。只在环带上放宽色域，保留内部线描。
    bands = np.zeros(shape, np.uint8)
    for x, y, r1, r2, r3, r4 in cfg["medallions"]:
        for radius, value in [(r2, 1), (r1, 0), (r4, 1), (r3, 0)]:
            cv.circle(bands, (x, y), radius, value, cv.FILLED)
    cap = polygons(shape, [cfg["eye_cap"]])
    result |= color_range(hsv, lab, "ring") & ((bands > 0) | cap)
    result |= color_range(hsv, lab, "rune") & rects(shape, [cfg["rune_rect"]])
    result |= color_range(hsv, lab, "scroll") & polygons(shape, cfg["scroll_corners"])
    x0, y0, x1, y1 = cfg["frame_gap_rect"]
    horizontal = np.ones((1, cfg["frame_close_px"]), np.uint8)
    patch = result[y0:y1, x0:x1].astype(np.uint8)
    result[y0:y1, x0:x1] = cv.morphologyEx(patch, cv.MORPH_CLOSE, horizontal)
    border = np.zeros(shape, np.uint8)
    for path in cfg["edge_paths"]:
        cv.polylines(border, [np.asarray(path, np.int32)], False, 1, cfg["edge_band_px"])
    outline = color_range(hsv, lab, "edge") & (border > 0)
    detail = np.zeros(shape, np.uint8)
    for path in cfg["detail_paths"]:
        cv.polylines(detail, [np.asarray(path, np.int32)], False, 1, cfg["detail_band_px"])
    outline |= (detail > 0) & color_range(hsv, lab, "detail")
    blocked = polygons(shape, cfg["exclude"]) & ~outline
    return result | outline | front_lights(lab, cfg), blocked


def frame_interior(shape, cfg):
    """只屏蔽大圆框的带内区域，保留两条边和遮在前面的装饰。"""
    cx, cy, rx, ry = cfg["inner"]
    y, x = np.ogrid[:shape[0], :shape[1]]
    dx = np.abs(x - cx)
    d = (np.hypot(dx / rx, (y - cy) / ry) - 1) * (rx + ry) / 2
    outside = np.interp(y, *zip(*cfg["outer_offsets"]))
    upper = y < np.interp(dx, *zip(*cfg["wing_top"]))
    left, right = cfg["pillar_x"]
    lower = (y > np.interp(dx, *zip(*cfg["wing_bottom"]))) & (x > left) & (x < right)
    line = cfg["stroke_px"]
    return (upper | lower) & (d > line) & (d < outside - line)


def back_mask(hsv, lab):
    cfg = CONFIG["back"]
    result = color_range(hsv, lab, "back_gold") | color_range(hsv, lab, "back_pearl")
    # 树干中的深色纹理、根须间的暗部仍由彩印表现。
    x, y, r = cfg["tree_circle"]
    tree = np.zeros(result.shape, np.uint8)
    cv.circle(tree, (x, y), r, 1, cv.FILLED)
    result[tree > 0] = color_range(hsv, lab, "tree")[tree > 0]
    frame = cfg["large_frame"]
    blocked = frame_interior(result.shape, frame)
    # 四角星的凹口也要沿边描金，避免外框在上下顶点断开。
    for x0, y0, x1, y1 in frame["star_rects"]:
        patch = result[y0:y1, x0:x1].astype(np.uint8)
        # 只追踪居中的星形负空间，忽略圆框中间的横向缝隙。
        _, labels = cv.connectedComponents(1 - patch)
        center = labels[patch.shape[0] // 2, patch.shape[1] // 2]
        if not center:
            continue
        dist = cv.distanceTransform((labels != center).astype(np.uint8),
                                    cv.DIST_L2, cv.DIST_MASK_PRECISE)
        blocked[y0:y1, x0:x1] &= dist > frame["stroke_px"]
    return result, blocked | rects(result.shape, cfg["exclude_rects"])


def gold_mask(rgb, side):
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2Lab)
    raw, blocked = (front_mask if side == "front" else back_mask)(hsv, lab)
    raw[blocked] = False
    k = CONFIG["close_size"]
    kernel = cv.getStructuringElement(cv.MORPH_CROSS, (k, k))
    closed = cv.morphologyEx(raw.astype(np.uint8), cv.MORPH_CLOSE, kernel)
    closed[blocked] = 0
    _, labels, stats, _ = cv.connectedComponentsWithStats(closed, connectivity=8)
    keep = stats[:, cv.CC_STAT_AREA] >= CONFIG["min_area"]
    keep[0] = False
    return keep[labels]


def save_jpeg(rgb, filename, dpi):
    cfg = CONFIG["jpeg"]
    im = Image.fromarray(rgb)
    for q in range(cfg["quality"], cfg["min_quality"] - 1, -1):
        data = BytesIO()
        im.save(data, "JPEG", quality=q, subsampling=cfg["subsampling"],
                optimize=True, dpi=dpi)
        if data.tell() <= cfg["max_bytes"] or q == cfg["min_quality"]:
            filename.write_bytes(data.getvalue())
            with Image.open(filename) as check:
                check.load()
                if check.size != im.size or check.mode != "RGB" or check.format != "JPEG":
                    raise ValueError(f"{filename} JPG 回读校验失败")
                print(f"{filename.name:16}  {check.width} × {check.height}  RGB   "
                      f"Q{q}  {data.tell():,} bytes")
            if data.tell() > cfg["max_bytes"]:
                print(f"注意：{filename} 已达到质量下限，仍超过配置的大小限制。")
            return
    raise ValueError("请检查 JPEG 质量上下限")


def save_side(side, out, dpi):
    path = source_path(side)
    rgb = read_aligned(path)
    mask = gold_mask(rgb, side)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[:, :, 3] = mask.astype(np.uint8) * 255
    save_jpeg(rgb, out / f"{side}_color.jpg", dpi)
    filename = out / f"{side}_gold.png"
    Image.fromarray(rgba).save(filename, dpi=dpi)
    with Image.open(filename) as check:
        if (check.size != CONFIG["size"] or check.mode != "RGBA"
                or not np.array_equal(np.asarray(check), rgba)):
            raise ValueError(f"{filename} 回读校验失败")
        print(f"{filename.name:16}  {check.width} × {check.height}  RGBA  "
              f"沉金占比 {mask.mean():.4%}  ({mask.sum():,} px)")
    preview = rgb.copy()
    a = CONFIG["preview_opacity"]
    preview[mask] = np.rint(rgb[mask] * (1 - a) + np.array([255, 0, 0]) * a).astype(np.uint8)
    return preview, mask.mean()


def export_eda_set(out):
    """不改变原图层，另存按实体板比例对齐的图层和裁边版放置参数。"""
    w, h = CONFIG["board_mm"]
    ppm = CONFIG["eda_px_per_mm"]
    size = (round(w * ppm), round(h * ppm))
    dpi = (ppm * 25.4,) * 2
    folder = out / "EDA_56x99"
    tight = folder / "trimmed"
    tight.mkdir(parents=True, exist_ok=True)
    files = []
    notes = [
        "嘉立创 EDA 专业版 | 双面图案对位 | 单位 mm",
        f"主目录四图均为 {size[0]} × {size[1]}，按原始板框全幅放置。",
        f"板框 {w:g} × {h:g}，板中心距板框左边 {w/2:g}、上边 {h/2:g}。",
        "1. 每次导入时选择 mm，锁定比例，宽设为 56，应显示高 99。",
        "2. 两张 JPG 在对应面的丝印层勾选放置原图。PNG 的黑色图案表示阻焊开窗，下面需要有铜。",
        "3. 坐标以板框左上角为参考，向右、向下为正。请将全幅图片中心对齐到板中心。",
        "4. 底面两图均是翻板后正读。顶视时应同时左右反读，若已自动镜像不要重复翻转。",
        "5. 全幅放置后，若属性面板显示的是黑色图形外框，不要把该外框再拉伸到 56 × 99。",
        "",
        "若导入时透明边界被忽略，改用 trimmed 内的 PNG 替代全幅 PNG。两种金层不能叠加。",
        "此时 JPG 仍按板框放置，裁边 PNG 按下表设置。中心偏移随板一起移动，与画布原点无关。",
    ]
    print(f"EDA 等比例版 {size[0]} × {size[1]}，整图 {w:g} × {h:g} mm")
    for side in ("front", "back"):
        # 从原始解码数据采样，避免对已经压缩的彩色 JPG 再压缩。
        rgb = Image.fromarray(read_aligned(source_path(side))).resize(size, Image.Resampling.LANCZOS)
        jpg = folder / f"{side}_color.jpg"
        save_jpeg(np.asarray(rgb), jpg, dpi)
        with Image.open(out / f"{side}_gold.png") as mask:
            alpha = mask.getchannel("A").resize(size, Image.Resampling.LANCZOS)
        alpha = alpha.point(lambda v: 255 if v >= 128 else 0)
        box = alpha.getbbox()
        if not box:
            raise ValueError(f"{side} 沉金层为空")
        x0, y0, x1, y1 = box
        gold = Image.new("RGBA", size, (0, 0, 0, 0))
        gold.putalpha(alpha)
        full = folder / f"{side}_gold.png"
        cut = tight / f"{side}_gold_trim.png"
        gold.save(full, dpi=dpi)
        gold.crop(box).save(cut, dpi=dpi)
        files.extend([jpg, full, cut])
        left, top = x0 / ppm, y0 / ppm
        width, height = (x1 - x0) / ppm, (y1 - y0) / ppm
        cx, cy = left + width/2, top + height/2
        line = (f"{cut.name}   宽 {width:.4f}  高 {height:.4f}  左距 {left:.4f}  上距 {top:.4f}  "
                f"中心 ({cx:.4f}, {cy:.4f})  相对板中心向右 {cx-w/2:+.4f}，向下 {cy-h/2:+.4f}")
        notes.append(line)
        print(line)
        # 裁边版按标注位置还原后，必须逐像素等于整幅版。
        restored = Image.new("L", size)
        with Image.open(cut) as check:
            restored.paste(check.getchannel("A"), (x0, y0))
        if restored.tobytes() != alpha.tobytes():
            raise ValueError(f"{cut} 对位检验失败")
    notes.extend(["", "分别检查两面对位。正面核对猫眼和 ZERO，背面核对树冠和底部文字。",
                  "本包是图层素材，不含板框、铜层或生产文件。"])
    guide = folder / "对位说明.txt"
    guide.write_text("\n".join(notes), encoding="utf-8-sig")
    with ZipFile(out / "EDA_56x99.zip", "w", compression=ZIP_DEFLATED) as package:
        for path in files + [guide]:
            package.write(path, path.relative_to(folder))


def add_corner_anchors(out):
    """仅在原尺寸金层写入四个对位方块，避免影响裁边版及预览图。"""
    n = CONFIG["anchor_px"]
    w, h = CONFIG["size"]
    if not 0 < n <= min(w, h) // 2:
        raise ValueError("锚点边长超出画布范围")
    for side in ("front", "back"):
        path = out / f"{side}_gold.png"
        with Image.open(path) as src:
            if src.size != (w, h) or src.mode != "RGBA":
                raise ValueError(f"{path} 的尺寸或颜色模式不符")
            image = src.copy()
            dpi = src.info.get("dpi")
        for x in (0, w - n):
            for y in (0, h - n):
                image.paste((0, 0, 0, 255), (x, y, x + n, y + n))
        image.save(path, **({"dpi": dpi} if dpi else {}))
        print(f"{path} 已添加四角 {n} × {n} px 对位锚点")


def export_pairs():
    """从同一个 RGB 数组生成配对图层。保留原像素版，并把锁比例版单独打包。"""
    from tempfile import TemporaryDirectory
    out = Path(CONFIG["paired_output"])
    out.mkdir(exist_ok=True)
    w, h = CONFIG["size"]
    width_mm, height_mm = CONFIG["locked_mm"]
    locked = (w, round(w * height_mm / width_mm))
    anchor = CONFIG["anchor_px"]
    # 等密度像素避免软件只采纳单轴 DPI。导入时按实际宽度设置毫米数。
    dpi = (round(w * 25.4 / width_mm),) * 2
    with TemporaryDirectory(dir=out) as tmp:
        with ZipFile(out / "EDA_locked_56x98.824.zip", "w", ZIP_DEFLATED) as package:
            for side in ("front", "back"):
                rgb = read_aligned(source_path(side))
                alpha = Image.fromarray(gold_mask(rgb, side).astype(np.uint8) * 255)
                for size, folder in ((CONFIG["size"], out), (locked, Path(tmp))):
                    color = Image.fromarray(rgb)
                    mask = alpha.copy()
                    if size != CONFIG["size"]:
                        color = color.resize(size, Image.Resampling.LANCZOS)
                        mask = alpha.resize(size, Image.Resampling.LANCZOS)
                        mask = mask.point(lambda v: 255 if v >= 128 else 0)
                    # 锚点在重采样结束后写入，保证四角各占完整 6×6 像素。
                    for x in (0, size[0] - anchor):
                        for y in (0, size[1] - anchor):
                            mask.paste(255, (x, y, x + anchor, y + anchor))
                    gold = Image.new("RGBA", size, (0, 0, 0, 0))
                    gold.putalpha(mask)
                    jpg = folder / f"{side}_color.jpg"
                    png = folder / f"{side}_gold.png"
                    save_jpeg(np.asarray(color), jpg, dpi)
                    gold.save(png, dpi=dpi)
                    with Image.open(jpg) as a, Image.open(png) as b:
                        if (a.size != b.size or a.size != size or b.mode != "RGBA"
                                or b.getbbox() != (0, 0, *size) or b.tobytes() != gold.tobytes()
                                or tuple(round(d) for d in b.info["dpi"]) != a.info["dpi"]):
                            raise ValueError(f"{side} 对位校验失败")
                    print(f"{png.name} 外接框覆盖整幅 {size}，已验证")
                    if folder != out:
                        for path in (jpg, png):
                            package.write(path, path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output2", action="store_true", help="仅生成新的四角对位图层及锁比例压缩包")
    group.add_argument("--anchors-only", action="store_true", help="仅更新现有原尺寸金层的四角")
    args = parser.parse_args()
    if args.output2:
        export_pairs()
        return
    out = Path(CONFIG["output"])
    if args.anchors_only:
        add_corner_anchors(out)
        return
    out.mkdir(exist_ok=True)
    # 实物长宽比与像素比例略有不同。分别写入水平、垂直分辨率。
    dpi = tuple(px * 25.4 / mm for px, mm in zip(CONFIG["size"], CONFIG["board_mm"]))
    previews, ratios = zip(*(save_side(side, out, dpi) for side in ("front", "back")))
    check = Image.fromarray(np.hstack(previews))
    check.save(out / "preview_check.png", dpi=dpi)
    print(f"preview_check.png  {check.width} × {check.height}  RGB")
    print(f"双面合计占双面画幅 {np.mean(ratios):.4%}")
    export_eda_set(out)
    add_corner_anchors(out)


if __name__ == "__main__":
    main()
