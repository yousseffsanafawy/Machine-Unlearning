// Run after startup with node smoke.mjs http://127.0.0.1:3000
import assert from "node:assert/strict";

const base = new URL(process.argv[2] || "http://127.0.0.1:3000");
async function get(path) {
  const response = await fetch(new URL(path, base), {redirect:"error",signal:AbortSignal.timeout(30000)});
  assert.equal(response.status,200,path);
  return response;
}
assert.match(await (await get("/")).text(),/Forget Me/);
assert.equal((await (await get("/api/health")).json()).status,"ok");
for (const partition of ["test","validation"]) {
  const data = await (await get("/api/results?partition="+partition)).json();
  assert.equal(data.partition,partition);
  assert.equal(data.rows.length,75);
  assert.equal(data.summary.length,5);
  assert.equal(new Set(data.rows.map(row=>row.run_id)).size,63);
  assert.ok(data.rows.every(row=>row.partition===partition));
  const defaults = data.rows.filter(row=>row.target==="P25" && row.seed===0);
  assert.equal(defaults.length,5);
  assert.ok(defaults.some(row=>row.method==="salun"));
  assert.equal(data.graphs.length,partition==="test"?7:4);
  for (const graph of data.graphs) {
    assert.ok(graph.url.startsWith("/api/graphs/"+partition+"/"));
    const res=await get(graph.url);
    assert.equal(res.headers.get("content-type"),"image/png");
    assert.equal(Buffer.from(await res.arrayBuffer()).subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  }
  console.log(partition, data.rows.length,"rows,",data.graphs.length,"verified PNG routes");
}
const invalid=await fetch(new URL("/api/unknown",base));
assert.equal(invalid.status,404);
console.log("Frontend smoke tests passed.");
