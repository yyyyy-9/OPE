"""Source fingerprints for unchanged symbols, separate from numerical evidence."""
import ast,hashlib

class ExistingSequentialBranches(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if node.name == 'trace' and node.args.kwonlyargs[-1].arg == 'intersection' and ast.unparse(node.args.kw_defaults[-1]) == 'None':
            node.args.kwonlyargs.pop()
            node.args.kw_defaults.pop()
        return node

    def visit_If(self,node):
        node=self.generic_visit(node)
        if (ast.unparse(node.test) == 'intersection is None' and len(node.orelse) == 1
                and ast.unparse(node.orelse[0]) == 'p, t, n, good = intersection(s, lo, lk, c, conic, a, ops)'):
            return node.body
        if isinstance(node.test,ast.Compare)and len(node.test.ops)==1 and isinstance(node.test.ops[0],ast.Eq)and isinstance(node.test.left,ast.Attribute)and node.test.left.attr=='kind'and len(node.test.comparators)==1 and isinstance(node.test.comparators[0],ast.Constant)and node.test.comparators[0].value=='grating':return node.orelse
        return node

def symbol_digest(source,name,transform=None):
    node=next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name==name)
    if transform=='existing-sequential-branches':node=ExistingSequentialBranches().visit(node)
    elif transform is not None:raise ValueError('Unknown integrity transform')
    return hashlib.sha256(ast.dump(node,include_attributes=False).encode('utf-8')).hexdigest()
