// Optional test, requires Node.js and the compiled ./atgcheck.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict"), cp=require('node:child_process');
const html=fs.readFileSync('ATG-Calculator.html','utf8'), elements={},inputs=[];
for(const m of html.matchAll(/<(\w+)[^>]*?\bid="([^"]+)"[^>]*>/g)){
 let el=elements[m[2]]={value:'0',get valueAsNumber(){return +this.value},style:{},checkValidity(){return this.value!=='';}};
 if(m[1]==='input')inputs.push(el);
}
let ctx={document:{getElementById:i=>elements[i],querySelectorAll:()=>inputs}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx);
assert.equal(inputs.length,8);
for(let i=0;i<5;i++){
 elements.ex.value=String(i);elements.ex.onchange();
 console.log(elements.decision.textContent);
 assert.match(elements.decision.textContent,[/At least 10 /,/At least 128 /,/Excluded/,/Unresolved/,/Unresolved/][i]);
}
elements.ex.value='0';elements.ex.onchange();elements.placement.value='1';elements.placement.onchange();
assert.match(elements.detail.textContent,/0.265871/);
inputs[2].value=10;inputs[2].oninput();assert.match(elements.decision.textContent,/Unresolved/);
inputs[2].value='';inputs[2].oninput();assert.equal(elements.out.hidden,true);
let seed=54321;
const int=n=>{seed=(1664525*seed+1013904223)>>>0;return Math.floor(seed*n/4294967296)};
const pow=n=>2**int(n+1);
for(let i=0;i<128;i++){
 let n=pow(20),d=pow(20),r=pow(20),t=int(2)*pow(20),h=int(2)*pow(20);
 let v=[n,d,r,t,h,int(16),1+int(120),2*pow(16)];
 let shape=i%2?[40,11,35,6,38]:ctx.search(v);
 let a=ctx.certify(v,shape);
 let output=cp.execFileSync('./atgcheck',[...v,...shape].map(String),{encoding:'utf8'});
 assert.equal(a.pin>BigInt(r),/Pinning:.*EXCLUDED/.test(output));
 assert.equal(a.group>BigInt(r),/Grouped contraction:.*EXCLUDED/.test(output));
 assert.equal(a.planar>BigInt(r),/Planar test: EXCLUDED/.test(output));
 let M=output.match(/Planar margin lower bound: (-?\d+)\//);
 if(M) assert.equal(a.margin,+M[1]/2**40);
}
console.log('Five presets, witness, boundary, input validation, and 128 C cross-checks passed.');
