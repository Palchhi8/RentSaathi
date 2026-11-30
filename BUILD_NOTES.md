# RentSaathi: Build Notes & Snag Log

- **Snag 1 (Vision/OpenCV):** ORB homography warp creates zero-padded margins along transformed image borders that register as large difference contours; resolved by warping a valid binary mask and eroding boundaries before computing image difference.
- **Snag 2 (Vision/Lighting):** Global lighting or shadow gradient shifts caused false-positive difference contours on clean vehicles; resolved by normalizing luminance offset between aligned pickup and return photos prior to thresholding.
- **Snag 3 (Vision/LLM):** LLM vision models occasionally wrap JSON outputs in markdown code fences or explanatory conversational text; resolved with regex-based defensive extraction and a single structured retry before falling back safely.
- **Snag 4 (Bookings/Availability):** Same-day return and next pickup handover required strict half-open interval comparison (`existing.start < end and existing.end > start`) to prevent same-day transitions from false-blocking consecutive bookings.
- **Snag 5 (Testing/SQLite):** Default in-memory SQLite (`sqlite:///:memory:`) creates isolated transient databases per connection causing "no such table" errors across FastAPI TestClient request threads; resolved by configuring `StaticPool` in test database fixtures.
- **Snag 6 (Auth/Dependencies):** Using Pydantic `EmailStr` requires the optional `email-validator` package to be explicitly installed in the environment; resolved by pinning `email-validator>=2.0.0` in `requirements.txt`.
- **Snag 7 (FastAPI/Headers):** Parameters named `authorization: Optional[str] = None` in path endpoints without `Header(None)` are treated by FastAPI as query parameters rather than request headers; resolved by declaring `Header(None)`.
