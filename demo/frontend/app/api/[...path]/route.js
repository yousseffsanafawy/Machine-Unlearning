// Only the demo's public API is reachable from the browser.
async function proxy(request) {
  const {pathname, search} = new URL(request.url);
  const allowed = request.method === "POST"
    ? pathname === "/api/infer"
    : /^\/api\/(health|results|graphs\/(?:validation|test)\/[a-zA-Z0-9_.-]+)$/.test(pathname);
  if (!allowed) return new Response(null, {status: 404});
  const origin = process.env.API_ORIGIN || "http://127.0.0.1:8000";
  try {
    const post = request.method === "POST";
    if (post && !request.headers.get("content-type")?.includes("application/json")) {
      return new Response(null, {status:415});
    }
    const res = await fetch(new URL(pathname + search, origin), {
      method: request.method,
      ...(post && {headers: {"Content-Type":"application/json"}, body: await request.text()}),
      cache: "no-store",
      signal: AbortSignal.timeout(post ? 120000 : 20000),
      redirect: "error",
    });
    return new Response(res.body, {status:res.status, headers:{
      "content-type": res.headers.get("content-type") || "application/json",
      "cache-control": "no-store", "x-content-type-options":"nosniff"
    }});
  } catch {
    return Response.json({detail:"The local evaluation service is unavailable. Check the API and try again."}, {status:503});
  }
}
export {proxy as GET, proxy as POST};
