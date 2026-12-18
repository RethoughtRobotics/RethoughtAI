"""Sessions in the live window: each saved with its prompt and the trainer's model it trains."""

from training import live, live_backend


def test_a_saved_session_names_its_model_and_an_unsaved_one_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(live_backend, 'AI', tmp_path)
    assert live.saved_sessions() == [] and live.session_model('Sweep_The_Table') == 'Sweep_The_Table'
    live.save_session('Sweep_The_Table', 'Move_The_Pepsi_Box_Live')  # a new task, continuing the box's model
    assert live.saved_sessions() == ['Sweep_The_Table']
    assert live.session_model('Sweep_The_Table') == 'Move_The_Pepsi_Box_Live'
