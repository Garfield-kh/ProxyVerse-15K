

import ast
import copy
import inspect
import textwrap

def rows(result):
    return result.get('entity_items', result.get('items', [])) or []

def normalise(item):
    if not isinstance(item, dict):
        return None
    out = dict(item)
    if 'cls' not in out:
        if 'code' in out:
            out['cls'] = out['code']
        elif 'kind' in out:
            out['cls'] = str(out['kind']).upper()
    if 'at' not in out and 'xy' in out:
        out['at'] = out['xy']
    return out

def finish(name, result, local):
    if not isinstance(result, dict):
        return result
    if name == 'bev':
        if 'go' in local:
            result['_ds_ground_owner'] = local['go']
        return result
    if name == 'arm_missing_matched':
        pg, pa = local['PG'], local['PA']
        if 'r' in local:
            result['entity_items'] = [dict(entity_ids=[pa[j][3]]) for i, j in zip(local['r'], local['c'])
                                      if local['Dm'][i, j] <= local['thr'] and pg[i][2] >= local['arm'] and pa[j][2] < local['arm']]
        return result
    if name == 'arm_miss_ref' and 'r' in local:
        result['entity_items'] = local['r'].get('entity_items', [])
        return result
    if name == 'ground_cc' and 'big' in local:
        import numpy as np
        ctx = local['ctx']
        owners = ctx.bev().get('_ds_ground_owner')
        if owners is not None:
            big = sorted(local['big'], key=lambda i: local['st'][i, 4])
            result['entity_items'] = []
            for item, component in zip(local['items'], big):
                indices = np.unique(owners[local['lab'] == component])
                ids = [ctx.objs[int(i)].get('id') for i in indices if 0 <= int(i) < len(ctx.objs)]
                result['entity_items'].append(dict(item, entity_ids=ids))
        return result
    if name == 'geom_defects':
        for kind, var in (('lampconn', 'lc'), ('float', 'fl')):
            if kind in result and var in local:
                result[kind]['entity_items'] = local[var]
        if 'bldstrip' in result and 'E' in local:
            elements, obs = local['E'], local['objs']
            def item(indices):
                return dict(at=[round(float(v), 1) for v in elements[indices[0]][4]],
                            ids=list(dict.fromkeys(obs[elements[i][6]].get('id') for i in indices)))
            maps = {kind: [item([i]) for i in local.get(var, [])]
                    for kind, var in (('vstrip', 'vs'), ('hstrip', 'hs'))}
            maps.update({kind: [item(group) for group in local.get(var, [])]
                         for kind, var in (('comb', 'combs'), ('stair', 'stairs'))})
            maps['hband'] = local.get('_ds_bands', [])
            result['bldstrip']['entity_kinds'] = maps
        return result
    if name == '_bs':
        result['entity_items'] = local['b'].get('entity_kinds', {}).get(local['kind'], result.get('items', []))
        return result
    combined = {
        'comb_fins': [('c', 'n_comb'), ('s', 'n_stair'), ('v', 'n_vstrip')],
        'stripes': [('h', 'n_hstrip'), ('b', 'n_hband')],
        'stair_far': [('c', 'n_comb'), ('s', 'n_stair'), ('t', 'n_thin_far')],
        'slab_float': [('a', 'n_tilt'), ('b', 'n_float')],
        'lamp_float': [('a', 'n_lampconn'), ('b', 'n_float')],
        'ground_broken': [('h', 'n_hole'), ('t', 'n_support_runs'), ('f', 'n_gfrag')],
    }
    if name in combined:
        fields = {}
        for var, field in combined[name]:
            value = local.get(var, [])
            fields[field] = rows(value) if isinstance(value, dict) else value
        result['entity_fields'] = fields
        result['entity_items'] = [x for group in fields.values() for x in group]
        return result
    if name in ('lampconn', 'float_parts'):
        result['entity_items'] = rows(local['l' if name == 'lampconn' else 'f'])
        return result
    if name == 'gfrag':
        result['entity_items'] = [normalise(x) for x in local.get('it', [])]
        return result
    if name == 'light_assembly':
        result['entity_items'] = [dict(x, id=x.get('id') or x.get('entity')) for x in local.get('V', [])]
        return result
    if name == 'veg_blob' and 'v' in local:
        v = local['v']
        result['entity_items'] = [dict(kind='untmpl', **x) for x in v['untmpl']] + [dict(kind='blob', **x) for x in v['blob']] + [dict(x, kind='env', at=x.get('xy')) for x in v['env']]
        return result
    candidates = None

    if name in ('w1_ground', 'w2_float_slab', 'w7_thin', 'w6_patch',
                'sv_side', 'sv_vehtmpl', 'sv_crown360', 'sv_bld_gtveh'):
        candidates = local.get('h')
    elif name == 'sv_vehgeom':
        candidates = [dict(x, id=x['a'], other=x['b'], cls='VEH_VEH_GEOM') for x in local.get('p', [])]
    elif name in ('edge_poke', 'lamp_mast', 'sv_vehobst'):
        h = local.get('h') or {}
        candidates = []
        for x in h.get('hits', []):
            if name == 'edge_poke':
                candidates.append(dict(x, id=x['a'], other=x['b'], cls='EDGE_POKE'))
            elif name == 'lamp_mast':
                candidates.append(dict(x, cls='+'.join(x['kinds'])))
            else:
                candidates.append(dict(x, id=x['veh'], other=x['obst'], cls='VEH_OBST'))
    elif name == 'traj_support':
        candidates = local.get('runs_all')
    elif isinstance(local.get('out'), list):
        candidates = local['out']
    elif isinstance(local.get('out'), dict):
        candidates = list(local['out'].values())
    elif isinstance(local.get('items'), list):
        candidates = local['items']
    if candidates is not None:
        result['entity_items'] = [normalise(x) for x in candidates if isinstance(x, dict)]

    alias = {'sv_bld_gtveh': 'BLD_ON_GTVEH', 'sv_vehtmpl': 'VEH_GENERIC',
             'sv_crown360': 'CROWN_OVER360'}
    if name in alias:
        result['entity_fields'] = {alias[name]: rows(result)}
    if name == 'lamp_mast':
        result['entity_fields'] = {
            'LAMP_POLE': rows(result),
            'LAMP_POLE_ROAD': [x for x in rows(result) if 'ROAD' in x.get('kinds', [])],
            'LAMP_POLE_UNDER_ARM': [x for x in rows(result) if 'UNDER_ARM' in x.get('kinds', [])],
            'LAMP_POLE_ADDED': [x for x in rows(result) if x.get('added')],
        }
    return result

def band_items(local):
    return [dict(at=[round(float(v), 1) for v in local['E'][i][4]],
                 ids=[local['objs'][local['E'][i][6]].get('id')])
            for i in local['BAND'] if local['inr'][i]]

class Returns(ast.NodeTransformer):
    def __init__(self, name):
        self.name = name

    def visit_FunctionDef(self, node):
        if node.name != self.name:
            return node
        node.decorator_list = []
        node.body = [v for stmt in node.body for v in self._visit_stmt(stmt)]
        return node

    def _visit_stmt(self, stmt):
        result = self.visit(stmt)
        return result if isinstance(result, list) else [result]

    def visit_Return(self, node):
        if node.value is not None:
            node.value = self.visit(node.value)
            node.value = ast.Call(ast.Name('_ds_finish', ast.Load()),
                                  [ast.Constant(self.name), node.value,
                                   ast.Call(ast.Name('locals', ast.Load()), [], [])], [])
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'dict':
            for kw in list(node.keywords):
                if kw.arg == 'items':
                    node.keywords.append(ast.keyword(arg='entity_items', value=Uncap().visit(copy.deepcopy(kw.value))))
                elif kw.arg in ('ids', 'bld', 'blds') and isinstance(kw.value, ast.Subscript) and isinstance(kw.value.slice, ast.Slice):
                    kw.value = kw.value.value
        return node

    def visit_ImportFrom(self, node):
        if self.name == 'arm_miss_ref' and node.module == 'ev2_score':
            return [node, ast.parse('arm_missing_matched = _ds_instrument(arm_missing_matched)').body[0]]
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        if self.name == 'geom_defects' and any(isinstance(t, ast.Name) and t.id == 'band_at' for t in node.targets):
            extra = ast.parse('_ds_bands = _ds_band_items(locals())').body[0]
            return [node, extra]
        return node

class Uncap(ast.NodeTransformer):
    def visit_Subscript(self, node):
        self.generic_visit(node)
        s = node.slice
        if isinstance(s, ast.Slice) and s.lower is None and s.step is None and isinstance(s.upper, ast.Constant) and isinstance(s.upper.value, int) and s.upper.value >= 4:
            return node.value
        return node

def instrument(fn):
    tree = Returns(fn.__name__).visit(ast.parse(textwrap.dedent(inspect.getsource(fn))))
    ast.fix_missing_locations(tree)
    env = dict(fn.__globals__, _ds_finish=finish, _ds_band_items=band_items, _ds_instrument=instrument)
    exec(compile(tree, inspect.getsourcefile(fn) or '<detector>', 'exec'), env)
    replacement = env[fn.__name__]

    import types
    fn.__globals__.update(_ds_finish=finish, _ds_band_items=band_items, _ds_instrument=instrument)
    return types.FunctionType(replacement.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)

def install(detectors, reglib):
    reglib.E2.geom_defects = instrument(reglib.E2.geom_defects)
    reglib.Ctx.bev = instrument(reglib.Ctx.bev)
    for name, fn in list(vars(detectors).items()):
        if inspect.isfunction(fn) and fn.__module__ == detectors.__name__ and fn.__name__ == name:
            setattr(detectors, name, instrument(fn))

    detectors.oid_ids = lambda ctx, oids, n=4: [ctx.objs[i].get('id') for i in oids]
    detectors.DETECTORS = {name: getattr(detectors, fn.__name__) for name, fn in detectors.DETECTORS.items()}
