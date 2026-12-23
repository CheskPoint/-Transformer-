from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
base=Path(__file__).resolve().parent

def verify_performance(page):
    table=page.get_by_role('region',name='当前模型综合性能表')
    table.wait_for()
    rows=table.locator('tbody tr')
    assert rows.count()==6
    origin='http://127.0.0.1:'+sys.argv[1]
    sources=page.request.get(origin+'/api/config').json()['files']
    def read(source):
        index=next(i for i,item in enumerate(sources) if item['source']==source)
        return page.request.get(f'{origin}/api/table/{index}').json()
    official=read('official/scores.csv')+read('resnet.csv')
    cross=read('web_v2/scores.csv')
    p6=read('GroceryViT/results/p6/speed/efficiency.csv')
    def pct(value):return f'{100*float(value):.2f}%'
    for row in rows.all():
        model=row.locator('th').inner_text().splitlines()[0]
        raw=model=='ResNet18'
        expected=next(r for r in official if r['model']==model and r['seed']=='42')
        actual=row.locator('td').all_inner_texts()
        assert actual[:4]==[pct(expected['fine_'+metric]) for metric in
                            ('accuracy','precision_present','recall_present','f1_macro_present')]
        if raw:
            assert all('未测试' in cell for cell in actual[4:6])
            legacy=next(r for r in p6 if r['model']=='M1' and r['seed']=='42')
            assert actual[6].startswith(f"{float(legacy['total_ms_median']):.2f} ms")
        else:
            web={r['split']:r for r in cross if r['model']==model and r['seed']=='42' and r['mode']=='fixed'}
            assert actual[4]==pct(web['known_test']['fine_accuracy'])
            assert actual[5].startswith(pct(web['unknown_test']['false_accept']))
            assert actual[6].startswith(f"{float(web['known_test']['cpu_fixed_median_ms']):.2f} ms")
    page.get_by_label('统计范围').select_option(label='多种子 · 42 / 43 / 44')
    assert rows.count()==3
    assert '91.99% ± 0.21' in rows.filter(has_text='SingleAttention+Melon').inner_text()
    page.get_by_label('分类层级').first.select_option('coarse')
    assert '95.90%' in rows.filter(has_text='SingleAttention+Melon').inner_text()
    print('PASS current dashboard: six single-seed rows match sources, separate multi-seed and coarse views')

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
    verify_performance(p)
    p.wait_for_selector('.latest tbody tr')
    assert p.locator('.rankings tbody tr').count()==12 and '92.92%' in p.locator('.rankings tbody tr').first.inner_text()
    p.get_by_text('学习率 · 36 组',exact=True).click()
    assert '89.53%' in p.locator('.rankings').inner_text()
    p.get_by_text('主模型复验',exact=True).click()
    assert p.locator('.latest tbody tr').count()==5
    p.get_by_text('早期基准实验 · V2 M1–M5',exact=True).click()
    p.wait_for_selector('.chart canvas')
    assert p.locator('.early-benchmarks tbody tr').count()==5
    print('Study OK',flush=True)
    p.goto(root+'scan')
    p.wait_for_selector('.labnav select')
    assert p.input_value('.labnav select')=='F42-Attention'
    p.locator('input[type=file]').first.set_input_files(img)
    p.get_by_text('开始识别',exact=True).click()
    p.wait_for_selector('.answer h2',timeout=70000)
    print('Result',p.inner_text('.answer h2'),flush=True)
    p.get_by_text('保存记录',exact=True).click()
    p.wait_for_selector('.toast')
    print(p.inner_text('.toast'),flush=True)
    p.goto(root+'study/1');p.wait_for_selector('.go')
    p.locator('input[value=ResNet18]').check()
    p.locator('input[type=file]').first.set_input_files(img)
    print('file set',p.inner_text('#preview'),flush=True);p.click('.go');p.wait_for_selector('#answer table',timeout=70000)
    assert 'ResNet18' in p.inner_text('#answer table')
    print('Compare OK',flush=True)
    p.goto(root+'study/2');p.wait_for_selector('#data table')
    for title in ['训练曲线','V3.2 · 图表']:
        p.select_option('#stage',label=title)
        p.wait_for_selector('canvas')
        if title.endswith('图表'):
            p.select_option('#file',index=1)
            p.wait_for_selector('#data tbody tr')
    p.goto(root+'study/3');p.wait_for_selector('#ds')
    p.goto(root+'study/4');p.wait_for_selector('.gallery article')
    assert p.locator('.gallery article').count()==3
    p.select_option('#group',label='重复 29 · Grid')
    p.select_option('#type',label='Melon')
    assert p.locator('.gallery article').count()==9
    p.goto(root+'study/5');p.wait_for_selector('.timeline')
    p.goto(root+'journal');p.wait_for_selector('input[type=search]')
    p.set_viewport_size({'width':390,'height':844})
    p.goto(root+'study')
    p.get_by_role('region',name='当前模型综合性能表').wait_for()
    assert p.evaluate('document.documentElement.scrollWidth')<=390
    p.goto(root+'study/2');p.wait_for_selector('#data table')
    assert p.evaluate('document.documentElement.scrollWidth')<=390
    assert not errors,errors
    b.close();print('PASS original Vue routes, upload, compare, charts, cases, history, mobile')

