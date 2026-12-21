// The opening flight: the globe, then the two regions with their scores, then the change map at Hasdeo.
// The scores and the change patches are never on screen together.

const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));

export function createOpening(stage, $) {
  const { cameras } = stage;
  const pins = $("pins");
  const beats = [...document.querySelectorAll("[data-beat]")];
  const singrauli = [82.4375, 24.083];
  const hasdeo = [82.8145, 22.838];
  let beat = 1;
  let run = 0; // a new run, or a skip, ends the one before it

  function setBeat(n) {
    beat = n;
    for (const el of beats) el.hidden = Number(el.dataset.beat) !== n;
    pins.hidden = n !== 2;
    place();
  }

  function place() {
    if (pins.hidden) return;
    for (const [id, at] of [["pin-hasdeo", hasdeo], ["pin-singrauli", singrauli]]) {
      const [x, y] = stage.project(at);
      const label = $(id).firstElementChild;
      const room = pins.clientWidth - label.offsetWidth - 12; // keep the label inside the frame
      $(id).style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      label.style.left = `${Math.min(-8, room - x).toFixed(1)}px`;
    }
  }
  stage.onMove(place);

  const last = (duration) => {
    setBeat(3);
    stage.show({ patches: true });
    return stage.go(cameras.area("opening"), duration);
  };

  return {
    get beat() { return beat; },
    /** Still pictures: the regions with their scores on the first screen. */
    still() {
      run += 1;
      stage.show({});
      stage.go(cameras.regions(), 0);
      setBeat(2);
    },
    async play() {
      const mine = (run += 1);
      const on = () => mine === run;
      $("skip-flight").hidden = false;
      stage.show({});
      await stage.go(cameras.regions(), 2200);
      if (!on()) return;
      setBeat(2);
      await wait(3200);
      if (!on()) return;
      await last(1800);
      if (on()) $("skip-flight").hidden = true;
    },
    /** End on the change map, from wherever the flight is. */
    finish(duration = 0) {
      run += 1;
      $("skip-flight").hidden = true;
      return last(duration);
    },
    /** The page has scrolled on: take the opening's labels off the map. */
    leave() {
      run += 1;
      $("skip-flight").hidden = true;
      pins.hidden = true;
    },
  };
}
