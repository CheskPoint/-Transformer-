"""Exercise live scan controls in Chrome with a simulated camera and local voice."""
from pathlib import Path
import io
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

from PIL import Image
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / 'shared/archive/GroceryStoreDataset-master/dataset/val/Fruit/Avocado/Avocado_003.jpg'
DEFAULT = 'F42-Attention'
QUICK = 'DeiT-A42'


def fake_camera(path):
    with Image.open(IMAGE) as image:
        y, u, v = image.resize((320, 240)).convert('YCbCr').split()
    frame = y.tobytes() + u.resize((160, 120)).tobytes() + v.resize((160, 120)).tobytes()
    path.write_bytes(b'YUV4MPEG2 W320 H240 F15:1 Ip A1:1 C420\n' + b''.join(
        b'FRAME\n' + frame for _ in range(15)
    ))


def exercise(page, url):
    page.add_init_script("""
        window.spoken = [];
        window.recognitions = [];
        const originalFetch = window.fetch;
        window.fetch = async (...args) => {
            const response = await originalFetch(...args);
            if (String(args[0]).includes('/api/v1/recognize?') && response.ok) {
                const payload = await response.clone().json();
                window.recognitions.push(payload.data.result);
            }
            return response;
        };
        window.SpeechSynthesisUtterance = class {
            constructor(text) { this.text = text; }
        };
        speechSynthesis.getVoices = () => [{
            localService: true, lang: 'zh-CN', voiceURI: 'test-zh'
        }];
        speechSynthesis.speak = utterance => window.spoken.push(utterance.text);
    """)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url + '/#/scan')
    model = page.get_by_label('识别模型')
    model.wait_for()
    assert model.input_value() == DEFAULT
    assert model.locator('option').count() == 3
    page.locator('input[type=file]').first.set_input_files(IMAGE)

    def recognize(button, expected_model, rotation='0', crop=''):
        count = page.evaluate('recognitions.length')
        with page.expect_response(lambda r: '/api/v1/recognize?' in r.url) as sent:
            page.get_by_role('button', name=button, exact=True).click()
        response = sent.value
        assert response.ok, response.text()
        query = parse_qs(urlparse(response.url).query, keep_blank_values=True)
        assert query == dict(model=[expected_model], rotation=[rotation], crop=[crop])
        page.wait_for_function('count => recognitions.length > count', arg=count)
        result = page.evaluate('recognitions.at(-1)')
        assert result['model'] == expected_model
        assert result['device'] == 'cpu' and result['weights']
        page.locator('.answer h2').wait_for()
        return result

    first = recognize('开始识别', DEFAULT)
    assert first['threshold'] == [0.98, 0.6]
    assert first['route'] == ('reject' if first['coarse']['score'] < 0.6 else 'fine' if first['fine']['score'] >= 0.98 and first['consistent'] else 'coarse')
    assert not page.locator('.result > details').evaluate('el => el.open')
    title = page.locator('.answer h2').inner_text()
    page.get_by_role('button', name='朗读结果').click()
    assert page.evaluate('spoken.at(-1)') == title
    again = recognize('重新识别', DEFAULT)
    assert all(again[key] == first[key] for key in ('sha', 'weight', 'route', 'fine', 'coarse'))

    model.select_option(QUICK)
    page.get_by_role('button', name='旋转', exact=True).click()
    page.get_by_role('button', name='手动裁剪').click()
    for label, value in zip('左上宽高', ['5', '7', '100', '110']):
        page.get_by_label(label, exact=True).fill(value)
    page.get_by_role('button', name='应用裁剪').click()
    edited = recognize('开始识别', QUICK, '90', '5,7,100,110')
    assert edited['sha'] == first['sha'] and edited['weight'] != first['weight']
    with Image.open(IMAGE) as image:
        image = image.convert('RGB').rotate(-90, expand=True).crop((5, 7, 105, 117))
        buf = io.BytesIO()
        image.save(buf, 'PNG')
    response = page.request.post(url + '/api/v1/recognize?model=' + QUICK,
                                 data=buf.getvalue(), headers={'x-vision': '1'})
    manual = response.json()['data']['result']
    assert all(manual[key] == edited[key] for key in ('route', 'fine', 'coarse', 'candidates'))

    page.get_by_role('button', name='打开摄像头').click()
    page.wait_for_function("() => document.querySelector('video')?.videoWidth > 0")
    page.get_by_role('button', name='拍照', exact=True).click()
    camera = recognize('开始识别', QUICK)
    assert camera['sha'] != first['sha']

    page.get_by_text('批量识别', exact=True).click()
    page.get_by_label('选择批量图片').set_input_files([
        dict(name=IMAGE.name, mimeType='image/jpeg', buffer=IMAGE.read_bytes()),
        dict(name='broken.jpg', mimeType='image/jpeg', buffer=b'broken'),
    ])
    page.get_by_role('button', name='开始批量识别').click()
    page.get_by_text('批量识别结束 · 2 / 2', exact=True).wait_for()
    rows = page.locator('.result ol li').all_text_contents()
    assert QUICK in rows[0] and '失败' in rows[1], rows
    assert not errors, errors
    print('PASS upload, gated result, speech text, retry, rotation/crop parity, camera, and batch with a failed image')


if __name__ == '__main__':
    with TemporaryDirectory() as folder, sync_playwright() as pw:
        camera = Path(folder) / 'camera.y4m'
        fake_camera(camera)
        browser = pw.chromium.launch(channel='chrome', args=[
            '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
            '--use-file-for-fake-video-capture=' + str(camera),
        ])
        try:
            page = browser.new_page(permissions=['camera'])
            page.set_default_timeout(60000)
            exercise(page, 'http://127.0.0.1:' + sys.argv[1])
        finally:
            browser.close()
