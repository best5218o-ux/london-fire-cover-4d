import asyncio,json
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']);g=await b.new_page();o={}
        for d in('2026-06-23','2026-05-12'):
            await g.goto(f'http://127.0.0.1:8200/?shot&low&day={d}');await g.wait_for_function('window.L4&&L4.D',timeout=120000)
            await g.evaluate(f"L4.loadDay('{d}')");await g.wait_for_timeout(1500)
            o[d]=await g.evaluate("(()=>{const o={};for(const r of 'PVK')for(const K of [1,3,5,8]){const n=L4.net(L4.plan(L4.D,r,K));o[r+K]=[n.g,n.l,n.n]}return o})()")
        json.dump(o,open('par_js.json','w'));await b.close()
asyncio.run(main())
