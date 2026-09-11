from live_analyzer import VoxShieldAnalyzer


analyzer = VoxShieldAnalyzer()


audio = (
    r"E:\Voice detection SIH\audio"
    r"\synthetic_xtts_test.wav"
)


result = analyzer.analyze(
    audio_path=audio,
    context_risk=0.80,
)