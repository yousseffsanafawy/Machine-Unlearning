"use client";
import { useEffect, useRef } from "react";

// Illustrative procedural surface. No face image or representation is loaded.
export default function Portrait() {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current.getContext("2d");
    c.setTransform(2, 0, 0, 2, 0, 0);
    c.clearRect(0,0,510,320);
    let state = 928;
    const random = () => (state = (state * 16807) % 2147483647) / 2147483647;
    function spot(x,y,w,h) { return Math.exp(-x*x/(w*w) - y*y/(h*h)); }
    for (let y=-135; y<136; y+=2.75) {
      const t = y/138;
      const width = 102*Math.sqrt(1-t*t)*(1-.24*Math.max(0,t));
      for (let a=-1.08; a<1.98; a+=.034) {
        const x = width*Math.sin(a), u = Math.abs(x);
        let z = 102*Math.cos(a)*Math.sqrt(1-t*t);
        z += 21*spot(x,y-18,13,40) + 24*spot(x,y-31,15,12) - 8*spot(x,y-44,20,5);
        z += 9*spot(u-35,y+25,29,10) - 16*spot(u-37,y+8,22,15) + 8*spot(u-37,y+6,16,5);
        z += 10*spot(u-53,y-22,21,22) + 11*spot(x,y-70,36,31);
        z += 8*spot(x,y-65+Math.pow(x/10,2),25,5) - 7*spot(x,y-71+Math.pow(x/10,2),26,3);
        z += 8*spot(x,y-78,23,5) + 13*spot(x,y-112,33,21);
        const px = 232+.875*x-.485*z;
        const py = 154+y+.1*x+.07*z;
        const drift = Math.pow(Math.max(0,(px-205)/150),1.5) * Math.pow(random(),3);
        const sx=px+drift*265, sy=py+(random()-.5)*drift*83;
        const light = .17+.48*spot(x+30,y+56,86,80)+.45*spot(x+5,y-24,28,82)
          -.48*spot(u-35,y+7,24,12)+.33*spot(x-38,y-20,31,27)+.35*spot(x,y-74,34,7);
        c.globalAlpha = Math.min(.99,Math.max(.08,light+random()*.21)-drift*.14);
        c.fillStyle = px>245 ? "#9bb7ff" : "#78f5d1";
        c.beginPath();
        c.arc(sx,sy,.55+random()*.65+drift*.9,0,Math.PI*2);
        c.fill();
      }
    }
  },[]);
  return <canvas aria-hidden="true" ref={ref} width="1020" height="640" />;
}
