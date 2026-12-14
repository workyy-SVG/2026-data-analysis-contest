from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image
import numpy as np
import sys
here=Path(sys.argv[1]).resolve()/"atlas"
with sync_playwright() as api:
    b=api.chromium.launch(executable_path='/usr/bin/chromium',args=['--enable-unsafe-swiftshader','--use-angle=swiftshader'])
    p=b.new_page(viewport={'width':1350,'height':930})
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.route('https://**', lambda route:route.abort())
    from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
    from threading import Thread
    from functools import partial
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=here))
    Thread(target=server.serve_forever,daemon=True).start()
    origin=f'http://127.0.0.1:{server.server_port}/'
    p.route('http://**',lambda r:r.continue_() if r.request.url.startswith(origin) else r.abort())
    p.goto(origin)
    p.wait_for_timeout(1800)
    print(errors,flush=True)
    p.screenshot(path='/tmp/a-screen.png')
    p.mouse.move(350,500)
    p.mouse.down()
    p.mouse.move(560,550,steps=6)
    p.mouse.up()
    p.wait_for_timeout(600)
    assert p.evaluate("!!document.querySelector('#plot canvas')")
    print(p.evaluate("document.getElementById('plot')._fullLayout.scene.camera.eye"))
    q=p.evaluate('D.plans.map((z,i)=>[simulate(z).slice(0,2),D.metrics[i].slice(0,2)])')
    for actual,expected in q:np.testing.assert_allclose(actual,expected)
    for i in [1,2,3,4,0]:
        p.locator('nav button').nth(i).click()
        p.wait_for_timeout(300)
        if i==1:
            for key in p.evaluate('Object.keys(D.series)'):p.select_option('#model',key)
        if i==3:
            for j in range(4):p.select_option('#preset',index=j)
            for j in range(5):p.select_option("#stress",index=j)
            p.locator('input').first.press('ArrowRight')
            assert p.evaluate('custom!==null')
            p.click('#reset')
        if i==4:
            for j in range(20):
                p.select_option('#sheet',str(j))
                p.locator('#gallery').evaluate('img=>img.decode()')
    p.set_viewport_size({'width':390,'height':844})
    p.wait_for_timeout(500)
    print('width',p.evaluate('document.documentElement.scrollWidth'))
    assert not errors,errors
    b.close()
print('PASS')
