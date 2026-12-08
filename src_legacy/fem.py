from dataclasses import *
from typing import *

import numpy as np 
from numpy import linalg, ndarray
import scipy
from scipy.sparse import csr_matrix, diags
import matplotlib.tri


## Include: core FEM, reflection, interpolation, Mesh, DOM.

dim = 2 # [TODO : implement dim = 1 and 3 ?]
tri = 3 #  [TODO : remove this global??]

@dataclass
class DOM: # (maybe [TODO]: other outer boundary such as hexagon/curve)
    n_resolves : int = 3
    bounds = (-2., 2., -1., 1.) # [x0, x1, y0, y1]
    
    def _sdf_gradchi(self, x, dists, glists) : return dists, glists
    
    def sdf_gradchi(self, x: ndarray): 
        # compute SDF and its gradients, x: [num, dim=2] 
        assert x.ndim==dim
        dists, grads = [], []
        dists += [x[:,0]-self.bounds[0], self.bounds[1]-x[:,0], # l,r,b,t
                x[:,1]-self.bounds[2], self.bounds[3]-x[:,1]]
        wall_grads = np.array([[1,0], [-1,0], [0,1],[0,-1]], float)
        grads = [np.broadcast_to(wall_grads[i], (x.shape[0], dim)).copy() 
                    for i in range(4)]
        
        dists, grads = self._sdf_gradchi(x, dists, grads) # downstream impl
        dists = np.column_stack(dists) # [N=x.shape[0], num "obs pieces"] 
        #e.g. 3circles with 2 rects will give 1+1+4+4 final dim
        minidx = dists.argmin(1) # closest piece obs
        chi = dists[np.arange(x.shape[0]), minidx]
        
        grad_chi = np.zeros((x.shape[0], dim)) 
        for j, G in enumerate(grads):
            mask = (minidx == j)
            if np.any(mask): grad_chi[mask] = G[mask]
        
        return chi, grad_chi 
    
    
    # # [TODO : dispatch to `_reflect` instead, this func only work for "good" domain]
    # def reflect(self, x: ndarray): # [num_point, dim=2]
    #     # compute Skorakhod reflects (eq 17): for chi(x) < 0 : y_hat = y-2*chi(x)*grad_chi
    #     x_hat = x.copy()
    #     for _ in range(self.n_resolves):
    #         chi, grad_chi = self.sdf_gradchi(x_hat)
    #         mask = (chi<0.) # (out)
    #         if not np.any(mask) : break # no penetration
    #         x_hat[mask] -= 2.*chi[mask, None]*grad_chi[mask]

    #     return x_hat, float(np.maximum(0., -chi).max())


@dataclass
class Mesh:
    nodes : np.ndarray # [N,dim]
    elements : np.ndarray # [M, tri=2/3/4]
    dom : DOM
    
    def __post_init__(self):

        self.nodes = np.asarray(self.nodes)
        self.elements = np.asarray(self.elements, int)
        
        # (TODO) : how about assert and assume already preprocessed
        valid_idx = np.unique(self.elements)
        assert not len(valid_idx) < len(self.nodes)
        
        self.N, self.M = len(self.nodes), len(self.elements) 
        self.edges = np.sort(np.concatenate(  # sorting is requred to correctly extract the 
                                            #boundary edges. (independent of direction)
            [self.elements[:, [0,1]], self.elements[:, [1,2]], self.elements[:, [2,0]]]
        , 0), 1)
        unqiue_e, count = np.unique(self.edges, axis=0,return_counts=True)
        self.bc_edges = unqiue_e[count == 1]
        self.bc_idx = np.unique(self.bc_edges)
        self.bc = self.nodes[self.bc_idx]
        
        x = self.nodes[self.elements] # [M, tri=3, dim]
        # [N, dim, dim] : each [[dx/dxi dx/deta], [dy/dxi, dy/deta]]
        J = np.stack((x[:, 1]-x[:,0], x[:, 2]-x[:,0]), -1) 
        detJ = linalg.det(J)
        if np.any(np.abs(detJ)<1e-14): raise ValueError("degenerate mesh founded")
        self.area = abs(detJ) / 2 
        self.invJ = linalg.inv(J)
        # - [j00 + j10, j01 + j11], [j00, j01], and [j10, j11]  
        Nxa, Nxb = self.invJ[:, 0, :], self.invJ[:, 1, :]
        Nxc = -(Nxa + Nxb)
        self.basis_grad = np.stack([Nxc, Nxa, Nxb], 1) # [M, 3, 2]
        
        # i.e. mass = zero(N) and for each loc in range(3): add.at(mass, elements[:,loc], area/3)
        self.mass = np.bincount(self.elements.ravel(), 
                                weights=np.repeat(self.area / 3.0, 3), 
                                minlength=self.N)
        assert np.all(self.mass > 0)
        # [TODO] try using scipy.sparse.diags instead of np.diag.
        # self.M_lump, self.M_lump_inv = np.diag(self.mass), np.diag(1. / self.mass)
        self.M_lump, self.M_lump_inv = diags(self.mass), diags(1./self.mass)
        self.tri = matplotlib.tri.Triangulation(*self.nodes.T, self.elements)
        self.find = self.tri.get_trifinder()
        self.tree = scipy.spatial.cKDTree(self.nodes, balanced_tree=True) # NB search
        
        rows = np.repeat(self.elements, 3, axis=1).ravel() # [M*3*3].ravel
        cols = np.tile(self.elements, (1,3)).ravel() # [M*3*3].ravel
        w_grad = (self.area[:, None, None] / 3.0) * self.basis_grad
        vx = np.tile(w_grad[:,:,0], (1,3)).ravel() / self.mass[rows] # [M*3*3]
        vy = np.tile(w_grad[:,:,1], (1,3)).ravel() / self.mass[rows] # [M*3*3]
        self.Dx = csr_matrix((vx, (rows, cols)), shape=(self.N, self.N)).tocoo()
        self.Dy = csr_matrix((vy, (rows, cols)), shape=(self.N, self.N)).tocoo()
        
        # elem_h = np.sqrt(2. * self.area)
        # self.node_h = np.zeros(self.N) # local mesh size
        # for loc in range(3): # tri 3
        #     val = elem_h/3.
        #     np.add.at(self.node_h, self.elements[:, loc], val)
        # self.h_max = float(self.node_h.max())
        
        ## set up handling boundary, suppose each edge boundary is e = b - a 
        # extract boundary edges along with its normal vector at its midpoint
        self.wall_a = self.nodes[self.edges[:, 0]] # a
        self.wall_e = self.nodes[self.edges[:, 1]] - self.wall_a # b-a
        
        self.wall_mid = self.wall_a+ .5*self.wall_e
        # make 90 deg clockwise rotation edge_vector @ [[0, 1], [-1, 0]] = [e_y, -e_x]
        self.wall_normal = np.column_stack([self.wall_e[:,1], -self.wall_e[:0]])
        self.wall_normal = self.wall_normal / linalg.norm(self.wall_normal, axis=1)[:,None]
        
        center = np.mean(self.nodes[self.elements], axis=1, )
        edge_to_ele = {} 
        for j, ele in enumerate(self.elements):
            for i, k in [(0,1), (1,2), (2,0)]:
                edge_to_ele[tuple(sorted((ele[i], ele[k])))] = j
        self.wall_owner = np.array([edge_to_ele[tuple(e)] for e in self.bc_edges])
        #check ensuring that normal is all outward
        flip = np.sum(self.wall_normal * (center[self.wall_owner] - self.wall_mid), axis=1)>0 
        self.wall_normal[flip] *=-1
        
        self.wall_tree = scipy.sparse.cKDTree(self.wall_mid, balanced_tree=True)
        self.wall_radius = linalg.norm(self.wall_e, axis=1).max()/2.
        

    def interp(self, x): 
        # get P1 bais weights (barycentric coord), x: [num, dim=2]
        e = self.find(x[:, 0], x[:, 1]) # [num,]
        isout = (e == -1) # out (chi<0)
        isin = np.logical_not(isout)

        enodes = np.zeros((x.shape[0], 3), dtype=int) # [num, 3]
        lambdas = np.zeros((x.shape[0], 3), dtype=float) # [num, 3], barycentric coord: [l0, l1, l2]
        
        if np.any(isin): # [lam0, lam1] = Jinv * (x - x0) and lam2 = 1 - lam0 - lam1
            e_in = e[isin]
            diff = x[isin] - self.nodes[self.elements[e_in, 0]] # [num_in, dim=2]
            lamb1_2 = np.einsum("abc, ac->ab", self.invJ[e_in], diff)
            lamb0 = 1.0 - lamb1_2.sum(1)
            
            lll = np.column_stack([lamb0, lamb1_2[:,0], lamb1_2[:,1]])
            # should we clip and normalize? i.e. lll.clip(0, 1), or np.maximum(lll, 0.0) then lll /= lll.sum(1)[:, None]
            enodes[isin] = self.elements[e_in]
            lambdas[isin] = lll
        
        if np.any(isout):
            # _, nearest_idx = self.tree.query(x[isout]) # [num_out,]
            # enodes[isout] = nearest_idx[:, None]
            # lambdas[isout, 0] =1. 
            
            out_pts = x[isout]
            _, cand = self.wall_tree.query(out_pts, k=min(4,len(self.wall_a))) #[num, 4] int
            cand = np.atleast_2d(cand)
            start_a, edges = self.wall_a[cand], self.wall_e[cand]

            # Snap point onto the nearest line segment mathematically
            t_proj = np.clip(
                np.sum((out_pts[:, None] - start_a) * edges, axis=2) 
                             / np.sum(edges * edges, axis=2), 
                    0, 1)
            proj_pts = start_a + t_proj[:, :, None] * edges
            
            best_idx = linalg.norm(out_pts[:, None] - proj_pts, axis=2).argmin(axis=1)
            best_walls = cand[np.arange(len(out_pts)), best_idx]
            snapped_pts = proj_pts[np.arange(len(out_pts)), best_idx]
            
            owners = self.wall_owner[best_walls]
            lam_out = np.einsum('abc,ac->ab', self.invJ[owners], 
                                snapped_pts - self.nodes[self.elements[owners, 0]])
            ## 1-xi-eta, xi, eta
            weights = np.maximum(np.column_stack([1 - lam_out.sum(1), lam_out]), 0)
            lambdas[isout] = weights / weights.sum(1)[:, None] # Normalize
            enodes[isout] = self.elements[owners]
            
        return enodes, lambdas 
    
    def reflect_step(self, start, proposal, max_bounces=8):
        """Exact ray-segment reflection from `start` to `proposal`.
        Returns (final_pos, total_hits).
        """
        pos = np.asarray(start, float).copy()
        disp = np.asarray(proposal, float) - pos
        hits = 0

        def cross2d(v1, v2):
            return v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]

        for bounce in range(max_bounces + 1):
            radius = linalg.norm(disp, axis=1) / 2.0 + self.wall_radius + 1e-10
            nearby = self.wall_tree.query_ball_point(pos + disp / 2.0, radius)

            p_ids = np.repeat(np.arange(len(pos)), [len(w) for w in nearby])
            if not len(p_ids):
                break
            w_ids = np.concatenate([w for w in nearby if w])

            move_vec, wall_vec = disp[p_ids], self.wall_e[w_ids]
            delta = self.wall_a[w_ids] - pos[p_ids]
            den = cross2d(move_vec, wall_vec)

            valid = np.abs(den) > 1e-15
            hit_time = np.full(len(p_ids), np.inf)
            hit_pos = np.full(len(p_ids), np.inf)
            hit_time[valid] = cross2d(delta[valid], wall_vec[valid]) / den[valid]
            hit_pos[valid] = cross2d(delta[valid], move_vec[valid]) / den[valid]

            is_hit = (
                valid
                & (hit_time >= -1e-9)
                & (hit_time < 1.0 - 1e-12)
                & (hit_pos >= -1e-9)
                & (hit_pos <= 1.0 + 1e-9)
            )
            is_hit &= np.sum(move_vec * self.wall_normal[w_ids], axis=1) > 1e-14

            first_time = np.full(len(pos), np.inf)
            np.minimum.at(first_time, p_ids[is_hit], np.maximum(hit_time[is_hit], 0.0))

            collided = np.isfinite(first_time)
            if not np.any(collided):
                break

            if bounce == max_bounces:
                raise RuntimeError("Reflection budget exhausted. Reduce the step or increase max_bounces.")
            hits += int(np.sum(collided))

            hit_wall = np.full(len(pos), len(self.wall_e))
            is_first = np.zeros(len(hit_time), bool)
            is_first[is_hit] = np.abs(hit_time[is_hit] - first_time[p_ids[is_hit]]) < 1e-8
            np.minimum.at(hit_wall, p_ids[is_first], w_ids[is_first])

            pos[~collided] += disp[~collided]
            disp[~collided] = 0.0

            n = self.wall_normal[hit_wall[collided]]
            t_hit = first_time[collided, None]

            pos[collided] += t_hit * disp[collided] - 1e-10 * n
            rem_disp = (1.0 - t_hit) * disp[collided]
            disp[collided] = rem_disp - 2.0 * np.sum(rem_disp * n, axis=1)[:, None] * n

        pos += disp
        return pos, hits


    def compute_relative_grad(self, f):
        # better 
        return np.column_stack([self.Dx @ f, self.Dy @ f])

def _get_quad(spec, ns=32, seed=555):
    if spec == 'axial4': 
        points= np.sqrt(2) * np.array([[1,0],[-1,0],[-0,1],[0,-1]],float) 
        w = np.full(4, 1/4)
    elif spec == 'axial5':
        points = np.sqrt(6) * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]],float)
        w = np.array([2/3, 1/12, 1/12, 1/12, 1/12], float)
    elif spec == 'gh9':
        z1d = np.array([-np.sqrt(3), 0, np.sqrt(3)])
        w1d = np.array([1/6, 2/3, 1/6])
        
        Z1, Z2 = np.meshgrid(z1d, z1d)
        W1, W2 = np.meshgrid(w1d, w1d)
        
        points = np.column_stack([Z1.ravel(), Z2.ravel()])
        w = (W1 * W2).ravel()
    elif spec == 'mc_adpt':
        assert ns >2 and ns %2==0
        rng = np.random.default_rng(seed)
        half_samples = rng.normal(size=(ns // 2, 2))
        
        points = np.vstack([half_samples, -half_samples])
        # _cov = (points.T@points) / ns
        # L = linalg.cholesky(_cov)
        
        # points = linalg.solve(L, points.T).T
        
        w = np.full(ns, 1 / ns)
    return points, w


@dataclass 
class StencilOps:
    
    x0 : np.ndarray 
    x1 : np.ndarray 
    w : np.ndarray # weights (log): quadrature * barycentric weight
    mass : np.ndarray 
    pent : int = 0

    def __post_init__(self):
        if np.any(self.w<-1e-13) : raise FloatingPointError
        self.w=np.maximum(self.w,0)
        keep = (self.w>1e-14)
        self.x0, self.x1, self.w = self.x0[keep], self.x1[keep], self.w[keep]
        self.n = len(self.mass)
        
        self.P = csr_matrix(self.w, (self.x0, self.x1), shape=(self.n, self.n))
        self.P.sum_duplicates() ; self.P.eliminate_zeros()
        
        self.x0=np.repeat(np.arange(self.n), np.diff(self.P.indptr))
        self.x1=self.P.indices.copy()
        
        self.w=self.P.data.copy()
        self.lgw = np.log(self.w)
        self.lgm= np.log(self.mass)
        
        self.row_err=float(np.max(np.abs(np.asarray(self.P.sum(1)).ravel()-1)))
        self.nnz_ratio=self.P.nnz/self.n**2        
        
        
    @classmethod
    def build(cls, mesh: Mesh, b, dt, kappa, spec='gh9', ns=32,seed=555):
        
        jump, ws = _get_quad(spec, ns, seed)
        x0 = np.tile(mesh.nodes, (len(ws), 1)) 
        x_half = ( 
            mesh.nodes[None] + dt * b[None] + np.sqrt(2*kappa*dt) * jump[:,None]
        ).reshape(-1, 2)
        x_1 = mesh.reflect_step(x0, x_half)

        verts, betas = mesh.interp(x_1)
        rows = np.repeat(np.tile(np.arange(mesh.N), len(ws), 3))
        Ws = ( 
            np.repeat(ws, mesh.N)[:,None] * betas
        ).ravel()
        
        return cls(rows, verts.ravel(), Ws, mesh.mass, 0., )
    
    
    # [TODO] put check assertion with direct matrix-vector product
    def feyn_bwd(self, logv): # sum_{e: i_e=i} w_e * varphi_{j_e} 
        out = np.full(self.n, -np.inf)
        # for e, source in enumerate(self.x0): # try more efficient: 
        #     out[source] = np.log(np.exp(out[source] + np.exp(
        #             self.lgw[e] + logv[self.x1[e]])
        # ))
        np.logaddexp.at(out, self.x0, self.lgw + logv[self.x1])
        return out
    
    def feyn_fwd(self, logv): # i.e. M^-1 @ Pi^T @ M^-1
        out = np.full(self.n, -np.inf) ### just replace source with targ and so on for foward sweep
        np.logaddexp.at(out, self.x1, self.lgw +logv[self.x0] +self.lgm[self.x0]) 
        return  out - self.lgm
    
    
# [TODO] move this to `solver.py` and seperate the feyn_bwd/fwd module
# @dataclass ## Create core class instead 
# class SLStenc0: # 3-branches SL-stencil for approximate ops U
    
#     x0 : np.ndarray 
#     x1 : np.ndarray 
#     w : np.ndarray # weights (log): quadrature * barycentric weight
#     mass : np.ndarray 
#     pent : int = 0
    
#     def __post_init__(self):
#         keep=(self.w > 1e-14) # filter out small weights
#         self.x0, self.x1, self.w = self.x0[keep], self.x1[keep], self.w[keep]
#         self.lgw = np.log(self.w)
#         self.lgm= np.log(self.mass)
#         self.n = len(self.mass)
#         row = np.bincount(self.x0, self.w, self.n)
#         self.row_err = float(np.max(np.abs(row-1.))) #

#         self.nnz_ratio = float(len(self.w)/float(self.n**2))
#     @classmethod
#     def build(cls, mesh: Mesh, b, dt, kappa): # construct SL-transition matrix
    
#         w_ms = [2/3, 1/12, 1/12, 1/12, 1/12] # see weight def eq. 17 for 2dim
#         alpha = np.sqrt(6*2*kappa*dt) # i.e. 6*d
#         jumps = np.array([[0,0],[alpha,0],[-alpha,0],[0,alpha],[0,-alpha]])
        
#         nidx = np.repeat(np.arange(mesh.N), 3) # 
#         ys, y_tilds, ws, count = [], [], [], 0
#         base = mesh.nodes +dt*b
#         for z, p in zip(jumps, w_ms):
#             feet, pent = mesh.reflect(base+z)
#             count = max(count, pent)
#             vert, beta = mesh.interp(feet)
#             ys += [nidx]
#             y_tilds += [vert.ravel()]
#             ws += [(p*beta).ravel()]
#         return cls(*(np.concatenate(X) for X in [ys, y_tilds, ws]), mesh.mass, count)
    
    
    
# @dataclass  # [TODO : move this to `solver`] ? 
# class Ekern: # interaction kernel E (implement entire drift b(t,x,rho_t))
#     nodes : ndarray
#     gamma : float = .02
#     sigma : float = .3
#     # block : int = 256
    
#     def __post_init__(self):
#         # quite big computation, [TODO] : use offload in batch
#         diff = self.nodes[:, None, :] - self.nodes[None, :, :] # [N, N, dim] 
#         self.E = self.gamma * np.exp(
#             -.5 * np.sum(diff**2,-1)/self.sigma**2) # is [N, N] symmetricj
#         self.dE = - (diff/self.sigma**2) *self.E[:,:, None] # [N, N, dim=2]
        
#     def field(self, mesh: Mesh, rho, logphi, kappa): 
        
#         rho_mass = rho * mesh.mass[None,:] # rho, logphi: [T, N] and mass : [N,]
#         logW = - rho_mass @ self.E.T / kappa # [T, N] x [N, N] -> [T, N]
#         b = - np.einsum('ijd, tj->tid', self.dE, rho_mass) # [T, N, 2], contract over source node j
#         rel_grad = np.array([ # [T, N, 2]
#             mesh.compute_relative_grad(lp) for lp in logphi # each grad -> (N, 2)
#         ])
#         r = -np.einsum('ijd, tj,tjd->ti', self.dE, rho_mass, rel_grad)
#         # try clipping, but stay like this [TODO]
#         # r = np.clip(r, -20, 20)
#         return logW, b, r


