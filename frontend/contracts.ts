/** Compatibility and result DTOs. Authoritative input types are generated from model_contract.json. */
export type Vec3 = [
    number,
    number,
    number
];
export interface Aperture {
    shape: 'circle' | 'ellipse' | 'rectangle' | 'annular' | 'unbounded';
    width_mm: number;
    height_mm: number;
    inner_mm?: number;
}
export interface Surface {
    id: string;
    kind: 'refract' | 'grating' | 'mirror' | 'stop' | 'block' | 'phase' | 'detector' | 'plane' | 'reference';
    origin_mm: Vec3;
    rotation_deg?: Vec3;
    radius_mm?: number;
    conic?: number;
    asphere?: number[];
    n_before: number;
    n_after: number;
    aperture: Aperture;
    phase_radius_mm?: number;
    phase_coeff_nm?: number[];
}
export interface System {
    schema_version: 'ope-sequential-v1';
    surfaces: Surface[];
    wavelength_nm: number;
    input_index: number;
}
export interface Field {
    id: string;
    origin_mm: Vec3;
}
export interface Analysis {
    field_y_mm?: number[];
    object_z_mm?: number;
    object_cone_rad?: number;
    wavelengths_nm?: number[];
    grid_size?: number;
    rings?: number;
    pupil_fraction?: number;
    stop_id?: string;
    remove_terms?: string[];
}
export interface Document {
    schema?: string;
    name?: string;
    system: System;
    fields?: Field[];
    analysis: Analysis;
    dispersion?: Record<string, {
        before?: string;
        after?: string;
    }>;
    source?: unknown;
}
export interface Wavefront {
    opd_nm: number[];
    valid: boolean[];
    pupil_xy_mm: number[][];
    grid_indices: number[];
    grid_axis_mm: number[];
    grid_size: number;
    rms_nm: number;
    pv_nm: number;
    aiming_max_error_mm: number;
    reference: {
        pupil_z_mm: number;
        sphere_center_mm: Vec3;
        mode: string;
        removed_terms: string[];
    };
}
export interface FieldResult {
    field_id: string;
    origin_mm: Vec3;
    wavelength_nm: number;
    spot: {
        count: number;
        centroid_mm: number[];
        rms_radius_mm: number;
        max_radius_mm: number;
    };
    spot_xy_mm: number[][];
    wavefront: Wavefront;
    pupil: {
        exit_z_mm: number;
        exit_radius_mm: number;
    };
    released_rays: number;
    received_rays: number;
}
export interface AnalysisResult {
    schema_version: 'ope-sequential-result-v1';
    document: Document;
    analyses: FieldResult[];
    geometry: {
        id: string;
        kind: string;
        rings: number;
        segments: number;
        positions_mm: number[][];
    }[];
    paths: {
        field_id: string;
        wavelength_nm: number;
        points_mm: number[][];
    }[];
    scene_hash: string;
    stop_id: string;
    backend: string;
    execution?: import('./execution.js').ExecutionRecord;
}
export interface InverseResult {
    stop_id?: string;
    stop_selection?: string;
    sampling?: { pupil_scope: string; grid_size: number };
    execution?: import('./execution.js').ExecutionRecord;
    convergence?: {
        converged: boolean;
        criterion: string;
        tolerance: number;
        gradient_max: number;
        reason: string;
        last_step_nm?: number;
    };
    schema_version: 'ope-compensation-v1';
    method?: string;
    backend?: string;
    converged?: boolean;
    actuator?: {
        mode: 'phase' | 'zernike_sag';
        surface_id: string;
        insert_index?: number | null;
        auto_inserted?: boolean;
        zernike_indexing?: string;
        zernike_terms?: number;
        norm_radius_mm?: number;
        freeze_piston_tilt?: boolean;
    };
    phase_insert_index?: number | null;
    coeff_nm: number[];
    phase_surface?: Surface | null;
    objective_before_nm2: number;
    objective_after_nm2: number;
    rms_before_nm?: number;
    rms_after_nm?: number;
    gradient_max: number;
    closure_evaluations: number;
    fields: {
        field_id: string;
        sampling?: { used: number; requested: number; geometric: number; illuminated: number };
        before_rms_nm: number;
        after_rms_nm: number;
        before_pv_nm: number;
        after_pv_nm: number;
        pupil_xy_mm: number[][];
        before_opd_nm: number[];
        after_opd_nm: number[];
    }[];
    held_out?: {
        field_id: string;
        before_rms_nm: number;
        after_rms_nm: number;
        samples: number;
    }[];
    optimizer?: {
        iterations: number;
        iteration_limit: number;
        termination: string;
        gradient_converged?: boolean;
        last_step_nm?: number;
    };
    bidirectional_metrics?: {
        field_index: number;
        field_id: string;
        max_backward_aim_error_mm: number;
        basis_projection_rms_nm: number;
        snell_gradient_rms_rad: number;
        before_rms_nm: number;
        after_rms_nm: number;
        before_spot_rms_um: number;
        after_spot_rms_um: number;
        after_image_plane_spot_rms_um?: number;
        after_closest_approach_rms_um?: number;
    };
    compensated_model?: Record<string, unknown> | null;
    status: string;
}
export interface OpticalEvent {
    event_id: number;
    id: string;
    componentId: string;
    p: Vec3;
    p_out: Vec3;
    k_in: Vec3;
    k_out: Vec3;
    medium_in: number;
    medium_out: number;
    weight: number;
    accepted: boolean;
    interaction: string;
}
export interface PathSegment {
    a: Vec3;
    b: Vec3;
    kind: 'free' | 'transfer';
}
export interface DetectorHit {
    detector_id: string;
    ray_id: string;
    source_id: number;
    lambda_nm: number;
    u: number;
    v: number;
    p: Vec3;
    k: Vec3;
    weight: number;
    pixel: [
        number,
        number
    ];
    geometric_weight: number;
    fp_transmission_product: number;
}
export interface NonSequentialResult {
    schema: 'ope-v03';
    scene: unknown;
    execution: import('./execution.js').ExecutionRecord;
    results: {
        detail: string;
        counts: Record<string, number>;
        budget: Record<string, number>;
        warnings: string[];
        detector_hits?: DetectorHit[];
        event_table?: OpticalEvent[];
        segment_table?: PathSegment[];
    };
    geometry?: unknown;
    display?: unknown;
}
export interface ScanResult {
    schema: 'ope-scan-v1';
    scene: unknown;
    execution: import('./execution.js').ExecutionRecord;
    scan: {
        points: {
            delta_pm: number;
            input: number;
            acceptance: number;
            output: number;
        }[];
        fwhm: {
            value: number | null;
            reason: string;
        };
        detector_id: string;
        spatial_samples: number;
        wavelength_samples: number;
    };
}
export interface ScalarResult {
    schema: 'ope-wave-result-v1';
    execution: import('./execution.js').ExecutionRecord;
    grid: {
        nx: number;
        ny: number;
        dx_mm: number;
        dy_mm: number;
        z_mm: number;
        position_mm: Vec3;
        u: Vec3;
        v: Vec3;
        normal: Vec3;
    };
    field?: {
        re: number[];
        im: number[];
    };
    metrics: Record<string, unknown>;
    warnings: string[];
    output_plane: number;
}
export type Result = AnalysisResult | InverseResult | NonSequentialResult | ScanResult | ScalarResult;
export interface Progress {
    phase: string;
    completed?: number;
    total?: number;
    evaluations?: number;
    loss_nm2?: number;
}
export interface Job {
    id: string;
    revision?: number;
    input_sha256?: string;
    request_sha256?: string;
    state: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
    progress?: Progress;
    result?: Result;
    error?: {
        code: string;
        message: string;
    };
}
export interface Envelope<T> {
    ok: boolean;
    data: T;
    error?: {
        code: string;
        message: string;
    };
}
