
def polygon_tokens(row):
    if 'polygon_tokens' in row:return row['polygon_tokens']
    if 'polygon_token' in row:return [row['polygon_token']]
    return []

if __name__=='__main__':
    polygons={None:'large road','named':'small road'}
    assert [polygons[t] for t in polygon_tokens({'polygon_tokens':[None,'named']})]==['large road','small road']
    assert polygon_tokens({})==[]
    assert polygon_tokens({'polygon_token':None})==[None]
    assert polygon_tokens({'polygon_tokens':[]})==[]
    print('PASS: null token retained, absent reference excluded, scalar null retained, empty collection retained')
