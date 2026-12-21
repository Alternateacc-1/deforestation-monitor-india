// The opening flight: the globe, then the two mapped squares, then down over the hills of Hasdeo, one winter to the next.

const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));

export function createOpening(stage, $) {
  const { cameras } = stage;
  const names = $("names");
  const beats = [...document.querySelectorAll("[data-beat]")];
  const at = { "name-singrauli": [82.437, 23.954], "name-hasdeo": [82.814, 22.709] };
  beats.forEach((el) => (el.hidden = true));
  let run = 0; // a new run, or a skip, ends the one before it

  function beat(n) {
    for (const el of beats) el.hidden = Number(el.dataset.beat) !== n;
    names.hidden = n !== 1;
    place();
  }

  function place() {
    if (names.hidden) return;
    for (const [id, c] of Object.entries(at)) {
      const [x, y] = stage.project(c);
      $(id).style.transform = `translate(${x.toFixed(1)}px, ${(y + 14).toFixed(1)}px) translateX(-50%)`;
    }
  }
  stage.onMove(() => {
    // dark words over the pale ground, light words around the globe
    document.documentElement.classList.toggle("landed", stage.camera.zoom > 5.5);
    place();
  });

  function land(duration, winter = 1) {
    beat(2);
    stage.show({ winter, patches: winter === 2 });
    return stage.go(stage.live ? cameras.land() : cameras.area("opening"), duration);
  }

  function words() {
    beat(3);
    $("skip-flight").hidden = true;
  }

  function rest() {
    stage.set({ winter: 2, patches: true });
    words();
  }

  return {
    async play() {
      const mine = (run += 1);
      const on = () => mine === run;
      $("skip-flight").hidden = false;
      stage.show({});
      if (innerHeight >= 700) {
        // on a very short screen there is no room for the two squares under the words
        await stage.go(cameras.regions(), 2300);
        if (!on()) return;
        beat(1);
        await wait(250);
        if (!on()) return;
        stage.raise();
        await wait(1050);
      }
      if (!on()) return;
      await land(2600);
      if (!on()) return;
      await Promise.all([stage.ready(), wait(700)]);
      if (on()) rest();
    },
    /** End over the hills, from wherever the flight is. */
    finish(duration = 0) {
      run += 1;
      const there = land(duration, 2);
      rest();
      return there;
    },
    /** The scroll has taken the camera: only the words of the last view stay. */
    settle() {
      run += 1;
      words();
    },
    /** The page has scrolled on. */
    leave() {
      run += 1;
      $("skip-flight").hidden = true;
      names.hidden = true;
    },
  };
}
