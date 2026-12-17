

N16 = "nuscenes_scene-0016"; N1085 = "nuscenes_scene-1085"; N0364 = "nuscenes_scene-0364"; N1048 = "nuscenes_scene-1048"
W13862 = "waymo_13862220583747475906_1260_000_1280_000"; W4655 = "waymo_4655005625668154134_560_000_580_000"
W17694 = "waymo_17694030326265859208_2340_000_2360_000"; W8126 = "waymo_8126606965364870152_985_090_1005_090"
W30779 = "waymo_30779396576054160_1880_000_1900_000"; W9175 = "waymo_9175749307679169289_5933_260_5953_260"
W9985 = "waymo_9985243312780923024_3049_720_3069_720"; W13585 = "waymo_13585809231635721258_1910_770_1930_770"
W3919 = "waymo_3919438171935923501_280_000_300_000"
BLD_BAD = ["v3first", "e2", "e3", "e16", "e17c", "e17d", "r5mc", "r6mc", "r7mc", "base"]
BLD_GOOD = ["SNAP17", "r10mc", "G2"]
CASES = [
 dict(id="D01", user_ref=[1], cls="楼", title="路边楼是面片、无厚度", detector=["thin_bld"], severity="gate", key=N16, roi={"frame": 101}, bad=BLD_BAD, good=BLD_GOOD,
      fix_hint="楼体进深 >= 3 m 且 高/进深 <= 4；面片按 LiDAR/OSM 补后墙"),
 dict(id="D02", user_ref=[2], cls="楼", title="拐角楼推断体伸到车道（挡路）", detector=["road_intrusion"], severity="gate", key=W13862, roi={"frame": 134},
      bad=["base", "v3first", "e2", "e3", "e16", "e17d"], good=["SNAP17", "r10mc", "r7mc"], fix_hint="推断体只背离路推；与车行道相交 <= 0.3 m"),
 dict(id="D03", user_ref=[3], cls="地面", title="地面碎、有空洞（俯视）", detector=["ground_gap", "ground_holes"], severity="gate", key=N16, roi=None, bad=["base", "v3first"], good=["SNAP17", "G2"],
      fix_hint="ground_fill 补洞；路径 30 m 内封闭空洞 >= 1 m2 不许有"),
 dict(id="D04", user_ref=[4], cls="车", title="分体方块车", detector=["old_vehicle"], severity="gate", key=W17694, roi=None, bad=["base"], good=["SNAP17"],
      fix_hint="所有车辆实体必须带 v4 vehicle_tmpl"),
 dict(id="D05", user_ref=[5], cls="楼", title="灰色长墙仍是薄片（>6 m 的墙按楼算）", detector=["thin_bld"], severity="gate", key=N16, roi=None, bad=["e2", "v3first"], good=["e3", "SNAP17"],
      fix_hint=">6 m 高的墙不改类为墙，按楼补体积"),
 dict(id="D06", user_ref=[6], cls="楼", title="挡风/隔音墙不许被补成楼", detector=["wall_to_bld_ref"], severity="gate", key="waymo_6324079979569135086_2372_300_2392_300", roi=None, bad=["e16"], good=["e17c", "e17d", "SNAP17"],
      fix_hint="墙链成员不并楼；<=3 m 无票薄片=墙（夹具取自 121 景搜索中 E16->E17 修掉的同类实例）"),
 dict(id="D07", user_ref=[7], cls="楼", title="竖鳍片/梳齿楼", detector=["comb_fins:n_comb+n_stair"], severity="gate", key=N16, roi=None, bad=["e16", "v3first", "e17c", "r5mc"], good=["SNAP17", "e17d", "r7mc"],
      fix_hint="窄齿削平（齿宽 < 1 m 的凹凸不许成排）"),
 dict(id="D08", user_ref=[8], cls="楼", title="远处楼成悬空斜长条", detector=["slab_float"], severity="gate", key="nuscenes_scene-0210", roi=None, bad=["e17c", "e16", "v3first"], good=["e17d", "SNAP17"],
      fix_hint="悬空楼落地；斜 poly 放平（夹具取自 121 景搜索中 E17c->E17d 修掉最多的一景）"),
 dict(id="D09", user_ref=[9], cls="楼", title="整楼成斜大薄板（旧版楼）", detector=["thin_bld", "tilt_slab", "plate_stack"], severity="gate", key=W4655, roi={"orbit": 11}, bad=["base", "v3first"], good=["SNAP17", "r10mc"],
      fix_hint="楼体按 LoD1 体块重建，不许斜薄板"),
 dict(id="D10", user_ref=[10], cls="楼", title="窗格/阳台挤出成梳齿", detector=["win_protrude"], severity="gate", key=W13862, roi=None, bad=["e16", "e17d", "v3first"], good=["SNAP17", "r10mc"],
      fix_hint="窗板贴墙 <= 0.3 m"),
 dict(id="D11", user_ref=[11], cls="方法", title="没用专业建筑重建算法", detector=[], severity="manual", key=None, roi=None, bad=[], good=[], fix_hint="方法问题，无法写成场景几何检测器"),
 dict(id="D12", user_ref=[12], cls="植被", title="DS 树/灌木是巨大灰白椭球、顶天", detector=["veg_blob"], severity="gate", key="nuscenes_scene-0916", roi=None, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="植被必须过模板；冠尺寸受照片+激光双约束"),
 dict(id="D13", user_ref=[13], cls="地面", title="DS 车头前路面碎块+白洞", detector=["ground_holes", "traj_support", "gfrag"], severity="gate", key=W8126, roi={"frame": 0}, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="DS 必须过 ground_fill；路径射线不许打空"),
 dict(id="D14", user_ref=[14], cls="楼", title="DS 远处楼碎成阶梯竖片、楼面横条纹", detector=["stair_far", "stripes"], severity="gate", key=W30779, roi={"frame": 42}, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="远景楼走固定 bld 工具；不许阶梯竖片/窗带横纹"),
 dict(id="D15", user_ref=[15], cls="杆", title="路灯灯头/灯臂悬空", detector=["lamp_float"], severity="gate", key=W9175, roi={"frame": 117}, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="灯头/灯臂必须连到杆（<= 0.15 m）；用 light 模板整体放置"),
 dict(id="D16", user_ref=[16], cls="杆", title="缺信号灯悬臂", detector=["arm_miss_ref"], severity="gate", key=W9985, roi=None, bad=["R9AB2", "R5SB3"], good=["G2"],
      fix_hint="杆定类后用 light/signal 模板（含悬臂），按照片定臂长朝向",
      revisions=["杆身在植被冠内（冠椭圆包住杆 xy）时两侧都不算有横臂（arm:=0）。原因 4604 (11.6,183.9)：褐色椭球冠把杆和标牌连成一个组件，假造 7 m 横臂；A 步改成枝干后检测器误报缺臂（D16 2->4）。修订后 16 景 修前 8 / 修后 7（3711 暴露 5 个 facade_post，gold 臂 6.5-13 m 也疑似组件桥接，待查）"]),
 dict(id="D17", user_ref=[17], cls="地面", title="DS 远处路面碎、露白（天空透过地面）", detector=["sky_below_horizon", "ground_holes"], severity="gate", key=W13585, roi={"frame": 197}, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="补 ground_fill；视野内地平线以下不许露天"),
 dict(id="D18", user_ref=[18], cls="地面", title="DS 路面前方中途断掉、露天", detector=["road_break_ref", "traj_support", "sky_below_horizon"], severity="gate", key=W3919, roi={"frame": 198}, bad=["R5SB3", "R9AB2"], good=["G2"],
      fix_hint="路面沿轨迹连续；首个断点不早于 gold"),
 dict(id="D19", user_ref=[19], cls="楼", title="一排平行斜薄片（台阶/斜坡状）", detector=["plate_stack"], severity="gate", key=W4655, roi=None, bad=["r5mc", "r6mc"], good=["r7mc", "SNAP17", "r10mc"],
      fix_hint="<=0.5 m 平板并入楼体或给墙的实体厚度，不许平行薄片阵列"),
 dict(id="D20", user_ref=[20], cls="楼", title="楼被树挖凹/树插进楼", detector=["tree_carve_ref"], severity="gate", key=N1085, roi=None, bad=["r5mc", "r6mc", "r7mc"], good=["SNAP17", "r10mc"],
      fix_hint="树避让不许挖楼；冠和楼重叠时缩树或保留整楼（G2 下限）"),
 dict(id="D21", user_ref=[21], cls="楼", title="31 m 高、进深 6.5 m 的楼看着是一面高墙", detector=["thin_bld"], severity="gate", key=N16, roi={"xy": [24.0, 34.1], "r": 20.0}, bad=["r5mc", "r6mc"], good=["SNAP17", "r10mc"],
      fix_hint="（ROI = 标注尺寸 31 m 高 / 68 m 长对应的 building_start_east 位置）进深取 max(观测, OSM)；高/进深 <= 4"),
 dict(id="D22", user_ref=[22], cls="楼", title="右侧楼群仍有竖薄片楼（orbit 第38帧）", detector=["thin_bld"], severity="gate", key=N16, roi={"v3orbit": {"centre": [-44.612542840076856, 47.513314228037615, 4.2303617954254165], "dist": 170.71945742055985, "elev": 38.0, "n": 120, "i": 38}, "box": [0.52, 0.36, 0.80, 0.84]}, bad=["r7mc", "r6mc", "r5mc"], good=["SNAP17", "r10mc"],
      fix_hint="同 D21"),
 dict(id="D23", user_ref=[23], cls="车", title="FP2 合成/渲染还是旧方块车", detector=["old_vehicle"], severity="gate", key=N0364, roi=None, bad=["r7final"], good=["SNAP17"],
      fix_hint="合成/渲染用 G2 同一套车层（v4/v4b）"),
 dict(id="D24", user_ref=[24], cls="楼", title="楼和树仍挤在一起（orbit 第7帧）", detector=["tree_carve_ref"], severity="gate", key=N1085, roi=None, bad=["r7mc", "r6mc"], good=["SNAP17", "r10mc"],
      fix_hint="同 D20"),
 dict(id="D25", user_ref=[25], cls="楼", title="路中间远处多出一个方块挡路", detector=["block_ahead"], severity="gate", key=W13862, roi={"frame": 187, "box": [0.30, 0.18, 0.66, 0.58], "maxd": 400.0}, bad=["r7mc", "r6mc"], good=["SNAP17", "r10mc"],
      fix_hint="推断体/远景楼不许站在车行道及行车走廊延长段（250 m）"),
 dict(id="D26", user_ref=[26], cls="流程", title="展示前没有系统自检、点过的问题复发", detector=["meta:registry_fixtures"], severity="meta", key=None, roi=None, bad=[], good=[],
      fix_hint="每版展示前跑 run_registry.py，核对全部 gate 用例"),
 dict(id="D27", user_ref=[27], cls="页面", title="页面版式上下排+可拖帧", detector=[], severity="manual", key=None, roi=None, bad=[], good=[], fix_hint="页面问题，非场景几何"),
 dict(id="D28", user_ref=[28], cls="评估", title="RSI 打分对路面裂开/断路不扣分", detector=["meta:eval_selftest"], severity="meta", key=None, roi=None, bad=[], good=[],
      fix_hint="eval v3 乘法闸门 + 缺陷注入单调性自测"),
 dict(id="D29", user_ref=[29], cls="评估", title="需要真实城市参考域（判别器）", detector=[], severity="manual", key=None, roi=None, bad=[], good=[],
      fix_hint="eval v2.1 几何统计距离只报告"),
 dict(id="D30", user_ref=[30], cls="车", title="v4 车层残留拼块车（0886 卡车、0471 装载机）", detector=["old_vehicle"], severity="gate", key="nuscenes_scene-0886", roi=None, bad=["vt_v4"], good=["vt_v4b", "SNAP17"],
      fix_hint="多部件同 GT id / 无 v4 标记的车换模板"),
 dict(id="D31", user_ref=[31], cls="杆", title="gold 信号灯灯头/横臂悬空、杆底悬空", detector=["light_assembly"], severity="gate", key="nuscenes_scene-0302", roi={"frame": 18}, bad=["SNAP17"], good=["lightfix"],
      fix_hint="lightfix_v24 规则：灯头/横臂与杆连通 <= 0.10 m、杆底接地 <= 0.20 m、模板不走样"),
]

F16_BAD = ["F121ty"]; F16_GOOD = ["F121f16d", "F121f16c", "F16fix"]
W1_BAD = ["F121f16c", "F121f16d"]; W1_GOOD = ["W1dev"]
CASES += [
 dict(id="D32", user_ref=[8, 15], cls="悬空", title="非楼静态实体悬空（车/杆/树/小物体，示例 0852 f229、0410 f197、1887 f198）", detector=["f16_classes:STATIC_FLOAT"],
      severity="gate", key="nuscenes_scene-0852", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step E f16_ground.land_all：只改 z 落地；簇一起落；挂件看接触；穿插变多退回；>1.5 m 只记录"),
 dict(id="D33", user_ref=[8], cls="悬空", title="动态车/人轨迹有悬空帧", detector=["f16_classes:TRACK_FLOAT"],
      severity="gate", key="waymo_1887497421568128425_94_000_114_000", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step E land_track：逐帧落地，贴 LiDAR 地面（<=0.3 m）的帧保留 GT z"),
 dict(id="D34", user_ref=[25, 35], cls="地面", title="实体/轨迹站在地面外（远景楼悬空、路尽头露天）", detector=["f16_classes:NO_GROUND+TRACK_NO_GROUND"],
      severity="gate", key="waymo_13186511704021307558_2000_000_2020_000", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step C 不删远景楼（延到最近地面）+ step H ground_apron（凸包补 terrain；F16_APRON_TRACKS=1 时 GT 轨迹也算范围）"),
 dict(id="D35", user_ref=[], cls="地面", title="地面 slab 比 LiDAR 地面低（坡道/台地，1085 坡道、1887）", detector=["f16_classes:GROUND_LIDAR"],
      severity="report", key="nuscenes_scene-1085", roi=None, bad=F16_BAD, good=[], src="geometry regression",
      fix_hint="f16 step G ground_patch（LiDAR 地面区域生长补块）；1085 树底 LiDAR 太稀未修完 -> 仅报告"),
 dict(id="D36", user_ref=[12], cls="植被", title="褐色实心椭球树（tree.bare 包络）", detector=["f16_classes:BARE_ENVELOPE"],
      severity="gate", key="waymo_1887497421568128425_94_000_114_000", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step A bare_fix：1 视角改 broadleaf，>=2 视角改 skeleton"),
 dict(id="D37", user_ref=[], cls="植被", title="非植被被当成树（冠柱 LiDAR >=300 点、植被 <3%）", detector=["f16_classes:NOT_VEG"],
      severity="gate", key="nuscenes_scene-0016", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step A crown_cap：删（fitted 的不删）"),
 dict(id="D38", user_ref=[12], cls="植被", title="冠超出 LiDAR 植被包络（超高/超宽/薄饼）", detector=["f16_classes:CROWN_OVER"],
      severity="gate", key="nuscenes_scene-0852", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step A crown_cap：冠顶截到 LiDAR 植被顶，平面限 p98+0.5 m"),
 dict(id="D39", user_ref=[1, 5, 22], cls="楼", title="推断纸片楼（组件内接宽 <1.5 m、高 >4 m、长宽比 >=3）", detector=["f16_classes:THIN_SHEET"],
      severity="gate", key="waymo_13619063687271391084_1519_680_1539_680", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step K f16_ground.thin_sheets：非实测按部件删（实测的只记录；冻结的 16 景跳过）"),
 dict(id="D40", user_ref=[37], cls="人/骑行", title="骑车人画成行人 / 自行车细到看不见", detector=["f16_classes:CYCLIST_GLYPH+CYCLIST_THIN"],
      severity="gate", key="waymo_4292360793125812833_3080_000_3100_000", roi=None, bad=F16_BAD, good=F16_GOOD, src="geometry regression",
      fix_hint="f16 step F f16_more.rider_fix：还原 GT 框 + 自行车/摩托 + 坐姿骑手；自行车最小可见：轮胎 >=0.10 m、车架/车把 >=0.08 m"),

 dict(id="D42", user_ref=[], cls="地面", title="地面扇形碎面/放射三角（大块非平面 gfill 或自交多边形被耳切成长条三角/扇形）", detector=["w1_ground:SLIVER_FAN+INVALID+FAN_FALLBACK"],
      severity="gate", key="nuscenes_scene-0016", roi=None, bad=W1_BAD, good=W1_GOOD, src="geometry regression",
      fix_hint="m_ground_tri：坏片 make_valid -> 2 m 格切分，边界 z 保留、内部膜面插值，压到既有地面下 2 cm"),
 dict(id="D43", user_ref=[], cls="地面", title="外围地面锯齿/梳齿边（2 m apron 格阶梯外沿、孤立格）", detector=["w1_ground:EDGE_STAIR+ISO_CELL"],
      severity="gate", key="nuscenes_scene-0016", roi=None, bad=W1_BAD, good=W1_GOOD, src="geometry regression",
      fix_hint="m_ground_edge：外环 4 格滑动平均平滑后按格裁切，格子沿平滑轮廓裁直"),
 dict(id="D44", user_ref=[], cls="地面", title="地面破洞 / 楼与地面之间露天的缺口（封闭洞 + 12 m 闭运算缺口）", detector=["w1_ground:GROUND_HOLE+GROUND_BAY"],
      severity="gate", key="nuscenes_scene-0373", roi=None, bad=W1_BAD, good=W1_GOOD, src="geometry regression",
      fix_hint="m_ground_edge：地面∪楼脚 12 m 闭运算后减楼脚补格；角点高度屏蔽泊松平滑，接缝钉到既有地面下 3 cm"),
 dict(id="D45", user_ref=[], cls="地面", title="地面 slab 顶点偏离 LiDAR 地面（深坑/帐篷状尖三角/gf 片陷在 LiDAR 下）", detector=["w1_ground:Z_OFF_LIDAR"],
      severity="gate", key="nuscenes_scene-0230", roi=None, bad=W1_BAD, good=W1_GOOD, src="geometry regression",
      fix_hint="m_ground_z：2 m 盘 LiDAR 地面 p10 双向校正（>0.5 m），6/15 m 盘只抬升；同一表面一致性 + 天桥保护；之后 m_ground_reland 落地"),
 dict(id="D41", user_ref=[], cls="悬空", title="离地斜薄板（倾斜 10-80°、厚 <0.3 m、单部件）", detector=["f16_classes:SLANTED_PLATE"],
      severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression",
      fix_hint="f16 step E：删；121 景修前修后都是 0（被别的步先处理了），只报告"),
]

W2_BAD = ["F121f16c", "F121f16d"]; W2_GOOD = ["W2dev"]
CASES += [
 dict(id="D46", user_ref=[], cls="斜板", title="地面 slab 斜立成板（>35°、落差 >1 m、LiDAR 地面不支持；apron 角点插到檐口/雨棚底）", detector=["w2_float_slab:STEEP_GROUND"],
      severity="gate", key="nuscenes_scene-0373", roi=None, bad=W2_BAD, good=W2_GOOD, src="geometry regression",
      fix_hint="m_slab_thin：角点 z 改读 LiDAR 地面（2 m 10 分位）或邻近非陡地面中位数；仍陡则整块删"),
 dict(id="D47", user_ref=[1, 5, 22], cls="斜板", title="推断薄墙/薄楼面板（宽 <0.6/1.5 m、长 >=6 m、高 >2.5 m）的立面 LiDAR 密度 < 周边地面的 1/10", detector=["w2_float_slab:THIN_PANEL"],
      severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression",
      fix_hint="m_slab_thin：整实体删（冻结景只记录）；121 景按相对密度判几乎都有 LiDAR 支持 -> 只报告"),
 dict(id="D48", user_ref=[36], cls="悬空", title="非圆截面圆柱成大板（截面比 >3、两维 >1 m；lightfix 把横臂 local z 当竖向延长）", detector=["w2_float_slab:FLAT_CYL"],
      severity="gate", key="waymo_17912777897400903477_2047_500_2067_500", roi=None, bad=W2_BAD, good=W2_GOOD, src="geometry regression",
      fix_hint="m_float_out：丢掉该部件（灯杆/横臂/灯头保留）"),
 dict(id="D49", user_ref=[32, 33, 36], cls="悬空", title="实体伸出地面范围外（脚下 slab <50%、3 m 环 <75%）", detector=["w2_float_slab:OFF_GROUND"],
      severity="gate", key="nuscenes_scene-1019", roi=None, bad=W2_BAD, good=W2_GOOD, src="geometry regression",
      fix_hint="m_float_out：脚下补 terrain 裙边（+1 m，<=40 m 时连桥到最近地面，z=LiDAR 地面否则线性）；>40 m 孤岛、非实测、结构点 <5 -> 整实体删"),
]

W3_BAD = ["F121f16c", "F121f16d", "F121f16t3"]; W3_GOOD = ["W3dev"]
CASES += [
 dict(id="D50", user_ref=[34], cls="车", title="车与车互相穿插（静态+逐帧；含静态车被移动 GT 轨迹扫过、嵌套重复框）", detector=["w3_vlt:VEH_INTERPEN"],
      severity="gate", key="waymo_13258835835415292197_965_000_985_000", roi=None, bad=W3_BAD, good=W3_GOOD, src="geometry regression",
      fix_hint="m_veh_interpen：移动轨迹 > 停放 > 帧多 > 体积大；弱者 嵌套>=0.8 整删 / 单框静态车被移动轨迹扫过>=0.3 冲突时段隐藏 / 否则地面 SAT 最小分离平移 <=1 m（静态一次、移动逐帧 <=0.5 m）；拖车-牵引车、双框铰接公交 <=0.35 允许；带世界部件的静态车按部件测，不用外包框"),
 dict(id="D51", user_ref=[34], cls="车", title="车翘起成斜板（车框 up 轴偏离全景车辆中位 up >15°）", detector=["w3_vlt:VEH_TIPPED"],
      severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression",
      fix_hint="m_veh_interpen R：up 轴拉回中位、保 yaw；121 景修前修后都是 0（13033 的'斜板'是 GT 垂直泊车的挡风玻璃面，非倾角）-> 只报告"),
 dict(id="D52", user_ref=[15, 31, 33, 36], cls="悬空", title="标志/横牌/路障/灯具悬空（lightfix scan 只查灯，牌子路障漏检）", detector=["w3_vlt:MOUNT_FLOAT"],
      severity="gate", key="waymo_5614471637960666943_6955_675_6975_675", roi=None, bad=W3_BAD, good=W3_GOOD, src="geometry regression",
      fix_hint="m_lamp_attach（lightfix 连通口径，目标扩到牌/板/路障/锥/桩/梁/门）：A 1 m 内有接地支撑/结构 -> 整体平移贴上；B 离地 <=0.35 m 或路障类 -> 落地；C 高处牌子 -> 非车行道上立杆（宽 >3 m 两端各一，带横臂）"),
 dict(id="D53", user_ref=[15, 31], cls="悬空", title="架空件同柱无杆 / 牌面脱离自身杆（铁路道口信号、标志牌面离杆 >0.1 m）", detector=["w3_vlt:MOUNT_FLOAT"],
      severity="gate", key="waymo_6324079979569135086_2372_300_2392_300", roi=None, bad=W3_BAD, good=W3_GOOD, src="geometry regression",
      fix_hint="m_lamp_attach：D 正下方 0.6 m 内有接地机柜/杆 -> 每柱一根从地面到最高悬空件的立杆；E 实体自身部件脱离自身杆 -> <=1 m 连接件"),
 dict(id="D54", user_ref=[], cls="楼", title="车/自车/骑车轨迹穿实测楼（traj_clip 只切推断部件；走廊内楼自类 LiDAR <=5 点）", detector=["w3_vlt:TRAJ_BLD"],
      severity="gate", key="nuscenes_scene-0405", roi=None, bad=W3_BAD, good=W3_GOOD, src="geometry regression",
      fix_hint="m_traj_bld：走廊 LiDAR <=5 -> 整面后退（<=2 m，0.1 m 步，不得新增任何轨迹事件）；不行则 footprint 减走廊、剩 <50% 整删；冻结 16 景只记录；行人事件只计数不动"),
]

SV_BAD = ["F121f16c", "F121f16d"]; SV_GOOD = ["SVcars"]
CASES += [
 dict(id="D55", user_ref=[], cls="车", title="侧向相机看得到（未遮挡）而 gold 缺的车 / 停放两轮 / 锥桶（A 级 <15 m 且未遮挡侧向 >=10 帧；B 级 <30 m 且 >=5 帧）", detector=["sv_side:SIDE_VEH_MISSING+SIDE_CONE_MISSING"],
      severity="gate", key="nuscenes_scene-0916", roi=None, bad=SV_BAD, good=SV_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_addcars.py：GT 框套 v4 车模板（replace_vehicles_v4.classify 无照片票 -> Waymo 通用轮式 / nuScenes size_fallback）；静止车单框 frame -1，行驶车按 gt360 逐帧框（前视帧号、关键帧插值、不外推）；E 步落地；穿楼/墙/篱笆的不补记 BLD_VS_GTCAR；骑行两轮、侧向人只计数"),
]

SVF_BAD = ["SVcars2"]; SVF_GOOD = ["SVfix"]
CASES += [
 dict(id="D56", user_ref=[34], cls="楼", title="楼/墙/篱笆占了 GT 车框（侧向 GT 车因穿楼补不进去，或已有车的框在楼里）", detector=["sv_bld_gtveh:BLD_ON_GTVEH"],
      severity="gate", key="nuscenes_scene-0124", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_bldyield.py：GT 框（长 0.3 m）内楼类 LiDAR（building/wall/fence）为 0 的部件让路——box 部件 traj_clip.retreat 整面后退（剩 <2 m 或 <8 m2 整部件删），楼 poly traj_clip.poly_retreat，墙/篱笆 prism 减框投影（<0.5 m2 丢）；新增碎块/thin3 的实体还原；没让出任何一辆车的切除还原；之后 sv_addcars 只补回这些车；冻结 16 景不跑"),
 dict(id="D57", user_ref=[], cls="车", title="车和车互相穿插（按渲染的模板部件算；静止车包络框假报不算）", detector=["sv_vehgeom:VEH_VEH_GEOM"],
      severity="gate", key="nuscenes_scene-0469", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_vehfix.py：ENVELOPE 静止车框改成部件紧框；STATIC_LIFETIME 静止框只在 GT 生命期内用（GT 在动就逐帧 GT 框）；GT_OVERLAP 重叠 >=30% 的帧按 sv_addcars 重复规则隐藏较小的一辆，其余帧整面后退较便宜的一辆（>=2 m，整条轨迹同一刀）；SCENE_OFFSET 回 GT xy/yaw；新增穿插的还原"),
]

W7_BAD = ["F121f16c", "F121f16d"]; W7_GOOD = ["W7dev"]
CASES += [
 dict(id="D65", user_ref=[1, 5, 22], cls="楼", title="纸片楼：楼体 footprint 组件内接宽 <1.5 m、高 >4 m（check_all THIN gate 同口径）", detector=["w7_thin:THIN_SHEET_BLD"],
      severity="gate", key="waymo_15166409572599113654_808_000_828_000", roi=None, bad=W7_BAD, good=W7_GOOD, src="geometry regression",
      fix_hint="m_thin_bld：按证据加厚（OSM/Overture 轮廓 > LiDAR 屋顶/侧立面连续点 > 80 m 内同向非薄楼进深中位数），矩形外延避开车行道/自车走廊/GT 轨迹/别的实体；无证据或无空间的推断纸片整删，实测不删"),
 dict(id="D66", user_ref=[21, 1, 5], cls="楼", title="高墙楼：高 >6 m、高/宽 >4、宽 <8 m（check_all SLABWALL gate 同口径）", detector=["w7_thin:SLABWALL_BLD"],
      severity="gate", key="nuscenes_scene-0230", roi=None, bad=W7_BAD, good=W7_GOOD, src="geometry regression",
      fix_hint="m_thin_bld：同 D65 的证据加厚；无证据保留（窄高塔可能是真的）"),
 dict(id="D67", user_ref=[7, 10, 14, 21], cls="楼", title="梳齿楼：单实体 footprint >=6 个 <1 m 的鳍/槽（check_all TEETH gate 同口径）", detector=["w7_thin:COMB_TEETH"],
      severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression",
      fix_hint="m_comb：poly 开闭运算 0.5 m（实测只闭不开）；部件并排 >=3 片细板合并成一块（首尾相接的不并）；挂在楼体上的孤立鳍片删（实测不删）"),
]

GM3_BAD = ["F121f16c"]; GM3_GOOD = ["GMfin"]; GM4_BAD = ["V2R4"]; GM4_GOOD = ["GMfin"]
GM2_BAD = ["V2R2"]; GM2_GOOD = ["GMedge"]
GM_BAD = ["V2R3"]; GM_GOOD = ["GMcurb"]
GMB_BAD = ["SVfinal"]; GMB_GOOD = ["GMB360"]
W6_BAD = ["F121f16c", "F121f16d"]; W6_GOOD = ["W6dev"]
CASES += [
 dict(id="D60", user_ref=[], cls="楼", title="推断长楼一个高度（单 box >=80 m 长）而结构 LiDAR 分段高度差 >4 m（巨型屏风楼）", detector=["w6_patch:BLD_ONE_HEIGHT"],
      severity="gate", key="nuscenes_scene-0220", roi=None, bad=W6_BAD, good=W6_GOOD, src="geometry regression",
      fix_hint="fixlib_v2.height_profile_from_lidar：沿长轴 10 m 分段取结构 LiDAR p98，<4 m 差合并，<=8 段，只降不升；先 trim_to_lidar_extent 去掉 LiDAR 看得到却没有结构点的端部"),
 dict(id="D61", user_ref=[1, 5, 22], cls="斜板", title="推断墙/楼沿长轴有 >=30% 长度在传感器看得到的地方没有结构 LiDAR（长条斜板/超长墙）", detector=["w6_patch:WALL_OVERLONG"],
      severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression",
      fix_hint="fixlib_v2.trim_to_lidar_extent：只剪端部、只剪看得到(3 m 环内有点)的 1 m 段，留 [首,末]支持段 +-1 m；<2 m 则改用 drop_entity no_lidar；121 景其余命中未逐个审帧 -> 只报告"),
 dict(id="D62", user_ref=[36], cls="悬空", title="树干/杆伸到地面以下 >2 m（场景边缘露成天空中的细杆）", detector=["w6_patch:BELOW_GROUND"],
      severity="gate", key="waymo_13585809231635721258_1910_770_1930_770", roi=None, bad=W6_BAD, good=W6_GOOD, src="geometry regression",
      fix_hint="fixlib_v2.clip_below_ground（脚下最高地面 slab 平面，否则 LiDAR 地面）；脚下无地面且推断、3 m 内无 LiDAR 地面 -> drop_entity off_ground"),
 dict(id="D63", user_ref=[19], cls="斜板", title="屋面/雨棚 poly 伸出到既没有结构 LiDAR（屋面高度 +-1.5 m）也没有楼体的地方（无柱尖角斜板）", detector=["w6_patch:ROOF_UNSUPPORTED"],
      severity="gate", key="nuscenes_scene-0927", roi=None, bad=W6_BAD, good=W6_GOOD, src="geometry regression",
      fix_hint="fixlib_v2.clip_to_lidar_support：屋面裁到 LiDAR 格(1 m, >=2 点)+下方楼体 footprint 的并集，取最大块，z 沿原平面；保留 <30% 不动"),
 dict(id="D64", user_ref=[], cls="灯", title="信号灯杆缺横臂：杆顶高度有一条没被任何实体覆盖的水平 LiDAR 点线（>=20 点、>=4 m）", detector=["w6_patch:ARM_MISSING"],
      severity="gate", key="waymo_9175749307679169289_5933_260_5953_260", roi=None, bad=W6_BAD, good=W6_GOOD, src="geometry regression",
      fix_hint="fixlib_v2.add_arm_from_lidar：10° 方向直方图取最密方向，从杆向外连续(间隙<=2.5 m)到最远点，加 role=arm 的 box 部件（0.2 m）"),
]
CASES += [
 dict(id="D68", user_ref=[4, 23, 30], cls="车", title="车画成通用方盒模板（Waymo 无照片票走 undetermined_generic：平顶无轮方块/上下两块）", detector=["sv_vehtmpl:VEH_GENERIC"],
      severity="gate", key="waymo_14964131310266936779_3292_850_3312_850", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_vehtmpl.py：改走 v4 决策链下一步 replace_vehicles_v4.size_fallback（GT 框尺寸，无照片票）+ vehicle_parts；Waymo category=CAT_OF；仍为通用的保留计数"),
 dict(id="D69", user_ref=[12], cls="植被", title="树冠超出 360° LiDAR 植被（侧向/后向巨型椭球树）", detector=["sv_crown360:CROWN_OVER360"],
      severity="gate", key="waymo_1306458236359471795_2524_330_2544_330", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_crown360.py：f16_post.crown_cap 原样（阈值不变）跑在 points_static_sem + points.npz 带 lidar_seg 的点（Waymo 15=植被）上；nuScenes 无 360° 语义不改"),
 dict(id="D70", user_ref=[], cls="楼", title="侧向/后向相机看到的楼缺失（360° LiDAR 立面，场景 1 m 内无实体）", detector=["sv_sidebld:SIDE_BLD_MISSING_SEG"],
      severity="report", key="waymo_10596949720463106554_1933_530_1953_530", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_sidebld.py：fp2 Lidar 竖直立面点，侧向 40 m 内、场景 1 m 内无实体，RANSAC 线 >=30 点/>=4 m/覆盖>=50%/顶>=4 m；只对 lidar_seg 判 building 的立面（Waymo）加 LoD1 棱柱：进深 KNNDepth、高 p70 柱顶、底 DTM-0.2，挖路/轨迹/已有实体/自由空间，<20 m2 或宽<4 m 丢；nuScenes 只计数"),
 dict(id="D71", user_ref=[34], cls="车", title="车穿进篱笆/灌木/树干（非楼障碍，sv_vehcheck 不查）", detector=["sv_vehobst:VEH_OBST"],
      severity="report", key="nuscenes_scene-1085", roi=None, bad=SVF_BAD, good=SVF_GOOD, src="geometry regression",
      fix_hint="sv_v25/sv_vehobst.py：补的车碰到非楼 prism -> f16_traj.fix_barriers（自类 LiDAR 门槛）；树干在车里 -> 整树水平平移 <=1.5 m（f16 B 范围）清掉，否则记录"),
 dict(id="D72", user_ref=[], cls="地面", title="路缘锯齿：地面锯齿外沿与楼立面之间的空洞条带（漏天）", detector=["curb_gap:CURB_GAP_AREA"],
      severity="gate", key="waymo_17694030326265859208_2340_000_2360_000", roi=None, bad=GM_BAD, good=GM_GOOD, src="geometry regression",
      fix_hint="final121_v2/modules/m_curb_gap.py：closing(地面∪楼足迹, 6 m) − 地面 − 楼，限相机路径 40 m；只补和地面相接且被楼围住/封闭的空洞；高度=邻近地面顶点 LSQ 平面（夹在其范围内），Waymo LiDAR 地面差 >0.5 m 否决"),
 dict(id="D73", user_ref=[], cls="地面", title="地面片从路缘戳穿路面/人行道（路边一排灰色锯齿三角）", detector=["edge_poke:EDGE_POKE_AREA"],
      severity="gate", key="nuscenes_scene-1003", roi=None, bad=GM2_BAD, good=GM2_GOOD, src="geometry regression",
      fix_hint="m_ground_edge EDGE_CLIP_OTHER：被路面类地面部分覆盖的 2 m 格裁成未覆盖部分，边界沿原路缘；检测 m_edge_poke.py（重叠处 0.5 m 采样，高出路面 3 cm 记刺出）"),
 dict(id="D74", user_ref=[], cls="地面", title="地面片自交/非平面大片被渲染器耳切成扇形大斜三角（ground_fill 片，old gold 无 gfill 层）", detector=["w1_ground:SLIVER_FAN+INVALID+FAN_FALLBACK"],
      severity="gate", key="nuscenes_scene-0364", roi=None, bad=GM3_BAD, good=GM3_GOOD, src="geometry regression",
      fix_hint="gold merge 通用最终步骤：m_ground_tri（make_valid + 2 m 格重剖分 + 边界调和高度）再 m_poke_clip；所有景都跑；同 D42 检测器，D74 固定 0364 回归"),
 dict(id="D75", user_ref=[], cls="灯杆", title="灯头/牌子的立杆插在车道上或停在横臂正下方（悬臂下多出竖杆）", detector=["lamp_mast:LAMP_POLE"],
      severity="gate", key="waymo_14018515129165961775_483_260_503_260", roi=None, bad=GM4_BAD, good=GM4_GOOD, src="geometry regression",
      fix_hint="根因 lightfix_v24 fix_head 同一 pass 内看不到兄弟灯头新加的悬臂、第 3 步落地不查车道；m_lamp_mast：删流水线新加的立杆，先挂横臂（沿轴延长自由端，总长<=18 m），再挂车道外立杆的新悬臂，都不行保留并列 UNFIXED"),
 dict(id="D76", user_ref=[], cls="楼", title="侧/后向缺楼（360 语义）：侧/后相机 40 m 内看得见、360 语义判为楼的激光立面，场景里什么都没有", detector=["side_bld360:SIDE_BLD_MISSING_sem360"],
      severity="report", key="nuscenes_scene-0378", roi=None, bad=GMB_BAD, good=GMB_GOOD, src="geometry regression",
      fix_hint="gm_360：GOLD_CAMS=all → fp2_build_r10 用 mat360.seeds360（360 立面 + 全相机 SegFormer 语义）做楼种子，360 射线自由空间，gm_combine 并入选中楼层"),
]

CASES += [dict(id="D77", user_ref=[], cls="ground", title="Terrain or sidewalk inside official GT polygon or validated partial paired-road-edge coverage at any height", detector=["terrain_inside_drivable"], severity="report", key=None, roi=None, bad=[], good=[], src="geometry regression", fix_hint="Once-per-entity clipping against smooth official GT drivable boundary; preserve categories and connected templates; existing four gates, poke and D74 unchanged")]
