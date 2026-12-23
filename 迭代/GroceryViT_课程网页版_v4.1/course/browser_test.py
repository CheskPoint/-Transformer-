from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
base=Path(__file__).resolve().parent
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='chrome',headless=True)
    p=b.new_page(viewport={'width':1440,'height':920})
    p.set_default_timeout(30000)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.on('response',lambda r:print(r.status,r.url,flush=True) if r.status>=400 else None)
    root='http://127.0.0.1:'+sys.argv[1]+'/#/'
    img=base.parent/'shared/archive/GroceryStoreDataset-master/dataset/val/Fruit/Avocado/Avocado_003.jpg'
    p.goto(root+'study')
    p.wait_for_selector('.chart canvas')
    p.screenshot(path=str(base/'study.png'))
    print('Study OK',flush=True)
    p.goto(root+'scan')
    p.wait_for_selector('.labnav select')
    assert p.input_value('.labnav select')=='SingleAttention+Melon'
    p.set_input_files('input[type=file]',img)
    p.get_by_text('开始识别',exact=True).click()
    p.wait_for_selector('.answer h2',timeout=70000)
    print('Result',p.inner_text('.answer h2'),flush=True)
    p.get_by_text('保存记录',exact=True).click()
    p.wait_for_selector('.toast')
    print(p.inner_text('.toast'),flush=True)
    p.screenshot(path=str(base/'scan.png'))
    p.goto(root+'study/1');p.wait_for_selector('.go')
    p.set_input_files('input[type=file]',img)
    print('file set',p.inner_text('#preview'),flush=True);p.click('.go');p.wait_for_selector('#answer table',timeout=70000)
    print('Compare OK',flush=True)
    p.goto(root+'study/2');p.wait_for_selector('#data table')
    p.screenshot(path=str(base/'experiments.png'))
    for title in ['训练曲线','V3.2 · 图表']:
        p.select_option('#stage',label=title)
        p.wait_for_selector('canvas')
        if title.endswith('图表'):
            p.select_option('#file',index=1)
            p.wait_for_selector('#data tbody tr')
    p.goto(root+'study/3');p.wait_for_selector('#ds')
    p.goto(root+'study/4');p.wait_for_selector('.gallery article')
    p.select_option('#type',label='Melon')
    assert p.locator('.gallery article').count()==9
    p.goto(root+'study/5');p.wait_for_selector('.timeline')
    p.goto(root+'journal');p.wait_for_selector('input[type=search]')
    p.set_viewport_size({'width':390,'height':844})
    p.goto(root+'study/2');p.wait_for_selector('#data table')
    p.screenshot(path=str(base/'mobile.png'),full_page=True)
    assert p.evaluate('document.documentElement.scrollWidth')<=390
    assert not errors,errors
    b.close();print('PASS original Vue routes, upload, compare, charts, cases, history, mobile')

