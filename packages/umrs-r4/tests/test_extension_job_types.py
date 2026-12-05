"""R4 registers its frontend-session durable lane through the real entry point."""

from umrs.extensions import load_extensions


def test_r4_registers_the_frontend_session_lane():
    ctx = load_extensions(("r4",))
    reg = ctx.job_types["frontend_session"]
    assert reg.build_lane.__name__ == "build_frontend_session_lane"
    assert load_extensions(()).job_types == {}
