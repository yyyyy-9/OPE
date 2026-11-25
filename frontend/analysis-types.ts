/** Numerical result DTOs. The physical input is defined only by model_contract. */
import type { ExecutionRecord } from './execution.js';
export interface Curve {
    pupil: number[];
    aberration_um: Array<number | null>;
    valid: boolean[];
}
export interface PSF {
    available?: boolean;
    reason?: string;
    values?: number[][];
    x_mm?: number[];
    image_basis?: number[][];
    model?: string;
    encircled_energy?: {
        radius_mm: number[];
        fraction: number[];
    };
}
export interface PerformanceItem {
    field_id: string;
    wavelength_nm: number;
    wavelength_weight: number;
    received_spectral_weight?: number;
    field_weight: number;
    spot: {
        count: number;
        centroid_mm: number[];
        rms_radius_mm: number;
        max_radius_mm: number;
    };
    spot_xy_mm: number[][];
    chief_image_mm: number[];
    chief_direction: number[];
    image_na: number;
    pupil_coverage: number;
    wavefront: {
        opd_nm: number[];
        valid: boolean[];
        pupil_xy_mm: number[][];
        grid_indices: number[];
        grid_axis_mm: number[];
        grid_size: number;
        rms_nm: number;
        pv_nm: number;
        reference: Record<string, unknown>;
    };
    ray_fan: {
        available?: boolean;
        reason?: string;
        tangential?: Curve;
        sagittal?: Curve;
    };
    field_curvature: {
        available?: boolean;
        reason?: string;
        tangential?: number | null;
        sagittal?: number | null;
    };
    psf: PSF;
}
export interface PerformanceField {
    field_id: string;
    mtf: {
        frequency_lp_mm: number[];
        geometric_tangential: number[];
        geometric_sagittal: number[];
        diffraction_tangential?: number[];
        diffraction_sagittal?: number[];
    };
    through_focus: {
        sampling_complete?: boolean;
        failures?: Array<{
            defocus_mm: number;
            reason: string;
            required_grid_size?: number;
        }>;
        defocus_mm: number[];
        frequency_lp_mm: number;
        geometric_tangential: number[];
        geometric_sagittal: number[];
        diffraction_tangential: Array<number | null> | null;
        diffraction_sagittal: Array<number | null> | null;
    };
}
export interface PerformanceResult {
    schema: 'ope-performance-v1';
    execution: ExecutionRecord;
    analyses: PerformanceItem[];
    fields: PerformanceField[];
    distortion: {
        wavelength_nm?: number;
        available?: boolean;
        reason?: string;
        points?: Array<{
            field_id: string;
            chief_xy_mm: number[];
            reference_xy_mm: number[];
            distortion_percent: number | null;
        }>;
        reference?: string;
    };
    seidel_basis: {
        available: boolean;
        reason?: string;
        coefficients_nm?: Record<string, number>;
        residual_rms_nm?: number;
        rank?: number;
        columns?: number;
    };
    sampling: {
        pupil_sampling?: 'exit_plane' | 'normalized_stop';
        grid_size: number;
        pupil_fraction: number;
        fft_size: number;
        fan_samples?: number;
        measure: string;
    };
    warnings: string[];
    failures: Array<{
        field_id: string;
        wavelength_nm: number;
        reason: string;
    }>;
}
