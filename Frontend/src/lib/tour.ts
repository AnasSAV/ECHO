/** Remembers in this browser that the tour was shown or skipped. */
const SEEN = "echo.tourSeen";

export function wasTourSeen(): boolean {
  try {
    return localStorage.getItem(SEEN) !== null;
  } catch {
    return true; // Without storage it would open on every visit
  }
}

export function rememberTour() {
  try {
    localStorage.setItem(SEEN, "1");
  } catch {
    // It can be shown again another time
  }
}
