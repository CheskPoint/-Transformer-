# 视觉与交互

深绿灰背景 #191D19，内容面 #242B23，主文字 #E9ECDF，副文字 #AFBBA9，交互色 #BBD39F，辅助色 #E1B87D。首页用衬线标题与插画纸袋，图鉴按商品插画分列，足迹按时间排列，取景区只标四角，研究室使用独立图表。设计实现位于 frontend/src/style.css。

插画生成器 scripts/vision_art.py 读取官方标签，以几何形态、自然色块、深色轮廓和表情构成透明 SVG，未使用品牌标志。细类 81 张与粗类 43 张，路径映射见 model_registry/catalog.json。相近品种用颜色、包装顶或外形区分，插画不代表精确外观。运行 .venv/Scripts/python.exe -m scripts.vision_art --check 核对文件内容、解析和索引。

键盘跳到正文、显式输入标签、可见焦点、原生按钮、aria-live 与错误提醒、减少动效和高对比度是主要辅助机制。简易模式使用大按钮，支持本机语音。WCAG 2.2 AA 相关检查范围与限制见 [测试记录](TEST_REPORT.md)。
