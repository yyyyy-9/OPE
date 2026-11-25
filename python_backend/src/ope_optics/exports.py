"""CSV serialization of frozen result records; text formula prefixes escaped."""
import csv,io,math,re
from .coherent import POLARIZATION_SCOPE

FIELD_COLUMNS = ['opl_mm','E_x_re','E_y_re','E_z_re','E_x_im','E_y_im','E_z_im','field_unavailable_reason']


def field_columns(hit):
    amplitude=hit.get('field')
    components=amplitude['re']+amplitude['im'] if amplitude is not None else [None]*6
    return [hit.get('opl_mm'),*components,hit.get('field_unavailable_reason')]

def csv_text(rows):
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    for row in rows:writer.writerow(["'"+x if isinstance(x,str)and re.match(r'^[\s\x00-\x1f]*[=+@-]',x)else''if x is None else x for x in row])
    return stream.getvalue()

def export_csv(doc,kind):
    if doc.get('schema')=='ope-optical-trace-v1':
        if kind == 'interference':
            maps = [row for row in doc.get('interference', []) if 'pixel_power' in row]
            if not maps:
                raise ValueError('Pixel power export requires a completed spatial_coherence=coherent trace.')
            header = ['detector_id','wavelength_nm','pixel_u','pixel_v','u_mm','v_mm','valid','relative_pixel_power']
            def records():
                yield header
                for result in maps:
                    width, height = result['detector_size_mm']
                    nx, ny = result['pixels_xy']
                    for v, line in enumerate(result['pixel_power']):
                        for u, value in enumerate(line):
                            valid = result['valid_pixels'][v][u]
                            yield [result['detector_id'], result['wavelength_nm'], u, v,
                                   ((u+.5)/nx-.5)*width, ((v+.5)/ny-.5)*height, int(valid), value if valid else None]
            return csv_text(records())
        if kind=='hits':
            polarized=doc.get('state_scope',{}).get('polarization')==POLARIZATION_SCOPE
            header=['detector_id','path_id','source_id','field_id','wavelength_nm','u_mm','v_mm','X_mm','Y_mm','Z_mm','weight','pixel_u','pixel_v']
            rows=[header+(FIELD_COLUMNS if polarized else [])]
            for h in doc['hits']:
                row=[h['detector_id'],h['ray_id'],h['source_id'],h['field_id'],h['wavelength_nm'],h['u_mm'],h['v_mm'],*h['position_mm'],h['weight'],*h['pixel']]
                rows.append(row+(field_columns(h) if polarized else []))
            return csv_text(rows)
        if kind=='detectors':return csv_text([['detector_id','name','count','weight','centroid_u_mm','centroid_v_mm','rms_radius_mm'],*[[d['id'],d['name'],d['count'],d['weight'],*(d['centroid_mm']or[None,None]),d['rms_radius_mm']]for d in doc['detectors']]])
        if kind=='rays':return csv_text([['path_id','source_id','field_id','surface_id','interaction','wavelength_nm','X_mm','Y_mm','Z_mm','kX','kY','kZ','n_before','n_after','opl_mm','accepted'],*[[r['id'],r['source_id'],r['field_id'],e['surface_id'],e['interaction'],r['wavelength_nm'],*e['position_mm'],*e['direction_out'],e['index_before'],e['index_after'],e.get('opl_mm'),e['accepted']]for r in doc['paths']for e in r['events']]])
        if kind=='by_group':
            from .postprocess import postprocess_result,format_csv
            return format_csv(postprocess_result(doc))
        if kind=='routes':
            from .postprocess import postprocess_result
            rows=postprocess_result(doc)['routes']
            return csv_text([['route_index','count','weight','detectors','surfaces'],*[[r['route_index'],r['count'],r['weight'],';'.join(r['detectors']),'->'.join(r['surface_ids'])]for r in rows]])
        raise ValueError('Choose rays, hits, detectors, interference, by_group or routes for a physical trace')
    if doc.get('schema')=='ope-performance-v1':
        if kind!='performance':raise ValueError('Choose performance for sequential image-quality data')
        return csv_text([['field_id','wavelength_nm','spot_rms_mm','opd_rms_nm','opd_pv_nm','image_NA','pupil_coverage'],*[[a['field_id'],a['wavelength_nm'],a['spot']['rms_radius_mm'],a['wavefront']['rms_nm'],a['wavefront']['pv_nm'],a['image_na'],a['pupil_coverage']]for a in doc['analyses']]])
    r=doc.get('results',{})
    if kind=='field':
        f=doc['field'];g=doc['grid'];rows=[['x_mm','y_mm','re','im','intensity','phase_rad']]
        rows.extend([(i%g['nx']-g['nx']/2)*g['dx_mm'],(i//g['nx']-g['ny']/2)*g['dy_mm'],v,f['im'][i],v*v+f['im'][i]**2,math.atan2(f['im'][i],v)]for i,v in enumerate(f['re']))
    elif kind=='scan':
        data=doc['scan'];rows=[['series','delta_pm','weight']]
        rows.extend([k,p['delta_pm'],p[k]]for p in data['points']for k in('input','acceptance','output'));rows.extend(['measured',p['delta_pm'],p['measured']]for p in data['measurement']['points'])
    elif kind=='detectors':
        rows=[['detector_id','name','hits','relative_weight','centroid_u_mm','centroid_v_mm','rms_mm','occupied_pixels']]
        rows.extend([d['id'],d['name'],d['hits'],d['weight'],*(d['centroid']or[None,None]),d['rms_mm'],len(d['pixels'])]for d in r['detectors'])
    elif kind=='hits':
        polarized=r.get('state_scope',{}).get('polarization')==POLARIZATION_SCOPE
        header=['detector','path_id','source_id','lambda_nm','u_mm','v_mm','X_mm','Y_mm','Z_mm','relative_weight','pixel_u','pixel_v','geometric_weight','fp_transmission_product','last_fp_T','last_fp_external_angle_deg']
        rows=[header+(FIELD_COLUMNS if polarized else [])]
        for h in r['detector_hits']:
            last=h['fp_history'][-1]if h['fp_history']else{}
            row=[h['detector_id'],h['ray_id'],h['source_id'],h['lambda_nm'],h['u'],h['v'],*h['p'],h['weight'],*h['pixel'],h['geometric_weight'],h['fp_transmission_product'],last.get('T'),last.get('theta_external_deg')]
            rows.append(row+(field_columns(h) if polarized else []))
    elif kind=='rays':
        rows=[['path_id','source_id','event_id','component','surface','lambda_nm','X_in_mm','Y_in_mm','Z_in_mm','kX_in','kY_in','kZ_in','X_out_mm','Y_out_mm','Z_out_mm','kX_out','kY_out','kZ_out','n_in','n_out','relative_weight','accepted','interaction','geometric_weight','fp_transmission_product','fp_T','fp_external_angle_deg','fp_gap_angle_deg','scatter_sample']]
        for ray in r['rays']:
            for item in ray['events']:
                e=r['event_table'][item]if type(item)is int else item;fp=e.get('fp',{});rows.append([ray['id'],ray['source_id'],e['event_id'],e['componentId'],e['id'],ray['lambda_nm'],*e['p'],*e['k_in'],*e['p_out'],*e['k_out'],e['medium_in'],e['medium_out'],e['weight'],int(e['accepted']),e['interaction'],e['geometric_weight'],e['fp_transmission_product'],fp.get('T'),fp.get('theta_external_deg'),fp.get('theta_gap_deg'),e.get('scatter_sample')])
    else:raise ValueError('Unknown CSV kind')
    return csv_text(rows)
