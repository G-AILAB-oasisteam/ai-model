from scripts.d_check import audit


def test_models():
    results=audit()
    assert results['f1']==results['f2']
