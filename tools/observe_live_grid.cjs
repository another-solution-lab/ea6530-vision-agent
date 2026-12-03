// Real Chrome / production streams. Outputs stay in the private acceptance directory.
const {chromium}=require('playwright'),fs=require('fs/promises'),path=require('path');
(async()=>{
  const seconds=Number(process.argv[2]||180),out=path.resolve(process.argv[3]||'artifacts/private/live-grid-observation');
  await fs.mkdir(out,{recursive:true});const browser=await chromium.launch({channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1600,height:1000},timezoneId:'Asia/Shanghai'});
  const result={duration_requested:seconds,errors:[],samples:[]},start=Date.now();
  page.on('pageerror',e=>result.errors.push(e.message));
  try{
    await page.goto('http://192.0.2.105:8765/#cameras');
    await page.waitForFunction(()=>document.querySelectorAll('#cameraGrid video').length===8,{},{timeout:30000});
    while(Date.now()-start<seconds*1000){
      const samples=await page.locator('#cameraGrid video').evaluateAll(videos=>videos.map(v=>{
        const q=v.getVideoPlaybackQuality?.();return {camera:v.closest('.camera-card')?.dataset.camera,ready:v.readyState,
          time:v.currentTime,width:v.videoWidth,height:v.videoHeight,paused:v.paused,error:v.error?.code||null,
          frames:q?.totalVideoFrames,dropped:q?.droppedVideoFrames};}));
      result.samples.push({elapsed:(Date.now()-start)/1000,cameras:samples});
      await fs.writeFile(path.join(out,'evidence.json'),JSON.stringify(result,null,2));
      if(result.samples.length===4)await page.screenshot({path:path.join(out,'eight-live.png'),fullPage:true});
      if(result.samples.length%3===1)console.log(JSON.stringify({elapsed:result.samples.at(-1).elapsed,
        playing:samples.filter(s=>s.ready>=2&&!s.paused).length,errors:result.errors.length}),{flush:true});
      await page.waitForTimeout(10000);
    }
    await page.screenshot({path:path.join(out,'final.png'),fullPage:true});
  }finally{await fs.writeFile(path.join(out,'evidence.json'),JSON.stringify(result,null,2));await browser.close();}
})().catch(e=>{console.error(e.stack);process.exitCode=1;});
