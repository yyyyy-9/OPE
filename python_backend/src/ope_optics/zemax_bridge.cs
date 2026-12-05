using System;
using System.IO;
using System.Reflection;
using System.Globalization;
using System.Collections.Generic;
using System.Web.Script.Serialization;
using System.Runtime.CompilerServices;

// One reusable native adapter. Case-specific numbers live in reviewed JSON/CSV, not here.
public class OpeZemaxBridge
{
    static string Install;
    static JavaScriptSerializer Json=new JavaScriptSerializer { MaxJsonLength=Int32.MaxValue };
    static Dictionary<string,object> Obj(object v){return (Dictionary<string,object>)v;}
    static object[] Arr(object v){return (object[])v;}
    static double N(object v){return Convert.ToDouble(v,CultureInfo.InvariantCulture);}
    static string D(double v){if(Double.IsNaN(v)||Double.IsInfinity(v))throw new Exception("Nonfinite optical value");return v.ToString("R",CultureInfo.InvariantCulture);}
    static object Safe(double v){return Double.IsNaN(v)||Double.IsInfinity(v)?null:(object)v;}
    static void Save(string dir,string file,object value){File.WriteAllText(Path.Combine(dir,file),Json.Serialize(value),new System.Text.UTF8Encoding(false));}
    static void Csv(StreamWriter w,double[] a){for(int i=0;i<a.Length;i++){if(i>0)w.Write(',');w.Write(D(a[i]));}w.WriteLine();}
    static void Stage(string s){Console.WriteLine(s);Console.Out.Flush();}
    [STAThread]
    public static int Main(string[] args)
    {
        try {
            Console.OutputEncoding=new System.Text.UTF8Encoding(false);Install=Path.GetFullPath(args[0]);
            AppDomain.CurrentDomain.AssemblyResolve+=delegate(object sender,ResolveEventArgs e){string f=Path.Combine(Install,new AssemblyName(e.Name).Name+".dll");return File.Exists(f)?Assembly.LoadFrom(f):null;};
            return Run(Path.GetFullPath(args[1]));
        }catch(Exception e){Console.Error.WriteLine(e);return 2;}
    }
    static object ReadMaterial(ZOSAPI.Editors.LDE.ILDERow row)
    {
        if(row.MaterialCell.Solve==ZOSAPI.Editors.SolveType.MaterialModel){
            var m=row.MaterialCell.GetSolveData()._S_MaterialModel;
            return new { model="model_glass",nd=m.IndexNd,vd=m.AbbeVd,dpgf=m.dPgF };
        }
        if(!String.IsNullOrWhiteSpace(row.Material)&&row.Material!="MIRROR")
            return new { model="catalog",name=row.Material,catalog=row.MaterialCatalog };
        return new { model="constant",name=row.Material };
    }
    static void WriteMaterial(ZOSAPI.IOpticalSystem s,ZOSAPI.Editors.LDE.ILDERow row,Dictionary<string,object> r)
    {
        row.MaterialCell.MakeSolveFixed();
        if(Convert.ToString(r["role"])=="mirror"){row.Material="MIRROR";return;}
        var m=r.ContainsKey("material")&&r["material"]!=null?Obj(r["material"]):new Dictionary<string,object>();
        string law=m.ContainsKey("model")?Convert.ToString(m["model"]):"constant";
        if(law=="catalog"){
            string catalog=m.ContainsKey("catalog")?Convert.ToString(m["catalog"]):"";
            catalog=Path.GetFileNameWithoutExtension(catalog);
            var catalogs=s.SystemData.MaterialCatalogs;
            if(catalog!=""&&!catalogs.IsCatalogInUse(catalog)&&!catalogs.AddCatalog(catalog))
                throw new Exception("Material catalog unavailable: "+catalog);
            row.Material=Convert.ToString(m["name"]);return;
        }
        row.Material="";
        double index=N(Arr(r["indices_after"])[0]);
        if(law!="model_glass"&&index==1)return;
        var solve=row.MaterialCell.CreateSolveType(ZOSAPI.Editors.SolveType.MaterialModel);
        var glass=solve._S_MaterialModel;
        glass.IndexNd=law=="model_glass"?N(m["nd"]):index;
        glass.AbbeVd=law=="model_glass"?N(m["vd"]):0;
        glass.dPgF=law=="model_glass"?N(m["dpgf"]):0;
        row.MaterialCell.SetSolveData(solve);
    }
    static List<object> ReadEvenTerms(ZOSAPI.Editors.LDE.ILDERow row)
    {
        var terms=new List<object>();
        if(row.Type==ZOSAPI.Editors.LDE.SurfaceType.EvenAspheric)
            for(int p=1;p<=8;p++)terms.Add(new { power=2*p,value=D(row.GetSurfaceCell(Parameter(p)).DoubleValue) });
        return terms;
    }
    static void WriteFace(ZOSAPI.IOpticalSystem s,ZOSAPI.Editors.LDE.ILDERow row,Dictionary<string,object> r,bool ignored=false)
    {
        if(Convert.ToString(r["surface_type"])=="even_asphere"){
            if(!row.ChangeType(row.GetSurfaceTypeSettings(ZOSAPI.Editors.LDE.SurfaceType.EvenAspheric)))throw new Exception("Surface type rejected");
            foreach(object term in Arr(r["even_coefficients"])){
                var t=Obj(term);int power=Convert.ToInt32(t["power"]);double value=N(t["value"]);
                if(power>16&&value!=0)throw new Exception("EvenAspheric term exceeds r16");
                if(power<=16)row.GetSurfaceCell(Parameter(power/2)).DoubleValue=value;
            }
        }
        row.RadiusCell.MakeSolveFixed();
        row.ConicCell.MakeSolveFixed();
        row.Comment=Convert.ToString(r["id"]);row.Radius=N(r["radius_mm"]);row.Conic=N(r["conic"]);
        if(!row.IsImage)WriteMaterial(s,row,r);
        string coat=r.ContainsKey("coating")&&r["coating"]!=null?Convert.ToString(r["coating"]).Trim():"";
        row.Coating=coat;
        if(row.SurfaceNumber==0||(ignored&&!r.ContainsKey("aperture")))return;
        var ap=Obj(r["aperture"]);
        bool autoUnbounded=!ignored&&Convert.ToString(ap["shape"])=="unbounded"
            &&r.ContainsKey("native_semi_diameter_solve")&&Convert.ToString(r["native_semi_diameter_solve"])=="Automatic"
            &&!(row.IsStop&&s.SystemData.Aperture.ApertureType==ZOSAPI.SystemData.ZemaxApertureType.FloatByStopSize);
        if(autoUnbounded){
            row.SemiDiameterCell.SetSolveData(row.SemiDiameterCell.CreateSolveType(ZOSAPI.Editors.SolveType.Automatic));
        }else{
            row.SemiDiameterCell.MakeSolveFixed();row.SemiDiameter=N(r["semi_diameter_mm"]);
        }
        if(r.ContainsKey("native_aperture_type")&&Convert.ToString(r["native_aperture_type"])=="FloatingAperture"&&Convert.ToString(ap["shape"])=="circle")
            row.ApertureData.ChangeApertureTypeSettings(row.ApertureData.CreateApertureTypeSettings(ZOSAPI.Editors.LDE.SurfaceApertureTypes.FloatingAperture));
        else {
            // Active imported faces already absorb decenter in their pose; dormant rows retain local offsets.
            object[] decenter=ignored&&r.ContainsKey("native_aperture_decenter_mm")?Arr(r["native_aperture_decenter_mm"]):null;
            WriteAperture(row,ap,decenter);
        }
    }
    static Dictionary<string,object> ReadCoordinateBreak(ZOSAPI.Editors.LDE.ILDERow row,string id)
    {
        var cb=(ZOSAPI.Editors.LDE.ISurfaceCoordinateBreak)row.SurfaceData;
        return new Dictionary<string,object>{
            {"native_surface",row.SurfaceNumber},{"id",id},{"thickness_mm",row.Thickness},
            {"dx",cb.Decenter_X},{"dy",cb.Decenter_Y},{"rx",cb.TiltAbout_X},{"ry",cb.TiltAbout_Y},
            {"rz",cb.TiltAbout_Z},{"order",cb.Order}
        };
    }
    static double CbVal(Dictionary<string,object> r,string shortKey,string longKey)
    {
        if(r.ContainsKey(shortKey)&&r[shortKey]!=null)return N(r[shortKey]);
        if(r.ContainsKey(longKey)&&r[longKey]!=null)return N(r[longKey]);
        return 0.0;
    }
    static void WriteCoordinateBreak(ZOSAPI.Editors.LDE.ILDERow row,Dictionary<string,object> r)
    {
        if(!row.ChangeType(row.GetSurfaceTypeSettings(ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak)))
            throw new Exception("Coordinate break rejected at "+r["id"]);
        var cb=(ZOSAPI.Editors.LDE.ISurfaceCoordinateBreak)row.SurfaceData;
        cb.Decenter_X=CbVal(r,"dx","decenter_x_mm");cb.Decenter_Y=CbVal(r,"dy","decenter_y_mm");
        cb.TiltAbout_X=CbVal(r,"rx","tilt_x_deg");cb.TiltAbout_Y=CbVal(r,"ry","tilt_y_deg");cb.TiltAbout_Z=CbVal(r,"rz","tilt_z_deg");
        cb.Order=r.ContainsKey("order")&&r["order"]!=null?Convert.ToInt32(r["order"]):0;
        row.Comment=Convert.ToString(r["id"]);row.Thickness=r.ContainsKey("thickness_mm")&&r["thickness_mm"]!=null?N(r["thickness_mm"]):0.0;
    }
    static object ReadIgnored(ZOSAPI.Editors.LDE.ILDERow row,string id)
    {
        if(row.Type==ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak){
            var cb=ReadCoordinateBreak(row,id);
            cb["type"]=row.Type.ToString();
            return cb;
        }
        var face=new Dictionary<string,object>{
            {"id",id},{"native_surface",row.SurfaceNumber},{"type",row.Type.ToString()},{"thickness_mm",row.Thickness}
        };
        if(row.Type!=ZOSAPI.Editors.LDE.SurfaceType.Standard&&row.Type!=ZOSAPI.Editors.LDE.SurfaceType.EvenAspheric)
            return face; // Still usable for tracing the selected configuration. Export reports the unsupported type.
        face["material"]=ReadMaterial(row);
        face["role"]=row.Material=="MIRROR"?"mirror":"refract";
        face["indices_after"]=new[]{1.0}; // WriteMaterial uses the catalog/model solve for dormant glass.
        face["radius_mm"]=Double.IsInfinity(row.Radius)?0:row.Radius;
        face["conic"]=row.Conic;
        face["even_coefficients"]=ReadEvenTerms(row);
        face["semi_diameter_mm"]=Safe(row.SemiDiameter)??0.0;
        face["chip_zone_mm"]=Safe(row.ChipZone);
        face["mechanical_semi_diameter_mm"]=Safe(row.MechanicalSemiDiameter);
        face["coating"]=row.Coating;
        face["tce"]=Safe(row.TCE);
        double dx,dy;
        string apertureType=row.ApertureData.CurrentType.ToString();
        face["native_aperture_type"]=apertureType;
        if(apertureType!="None"&&apertureType!="FloatingAperture"&&apertureType!="CircularAperture"&&
                apertureType!="EllipticalAperture"&&apertureType!="RectangularAperture")
            return face; // Opaque dormant geometry can be inspected; replay requires its aperture data.
        face["aperture"]=ReadAperture(row,out dx,out dy,true);
        face["native_aperture_decenter_mm"]=new[]{dx,dy};
        return face;
    }
    static void WriteIgnored(ZOSAPI.IOpticalSystem s,ZOSAPI.Editors.LDE.ILDERow row,Dictionary<string,object> r)
    {
        if(!r.ContainsKey("thickness_mm"))throw new Exception("Reimport the source ZMX to recover missing ignored row data at "+r["id"]);
        var type=(ZOSAPI.Editors.LDE.SurfaceType)Enum.Parse(typeof(ZOSAPI.Editors.LDE.SurfaceType),Convert.ToString(r["type"]));
        if(type==ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak){
            if(!r.ContainsKey("order"))throw new Exception("Reimport the source ZMX to recover the ignored coordinate break parameters at "+r["id"]);
            WriteCoordinateBreak(row,r);
        }else{
            bool even=type==ZOSAPI.Editors.LDE.SurfaceType.EvenAspheric;
            if(!even&&type!=ZOSAPI.Editors.LDE.SurfaceType.Standard)throw new Exception("Unsupported ignored surface type in native layout: "+type);
            if(even&&!r.ContainsKey("even_coefficients"))throw new Exception("Reimport the source ZMX to recover the ignored asphere coefficients at "+r["id"]);
            if(r.ContainsKey("native_aperture_type")&&!r.ContainsKey("aperture"))throw new Exception("Unsupported ignored aperture at "+r["id"]+": "+r["native_aperture_type"]);
            var face=new Dictionary<string,object>(r);
            face["surface_type"]=even?"even_asphere":"standard";
            WriteFace(s,row,face,true);
            row.Thickness=N(r["thickness_mm"]);
            if(r.ContainsKey("chip_zone_mm")&&r["chip_zone_mm"]!=null)row.ChipZone=N(r["chip_zone_mm"]);
            if(r.ContainsKey("mechanical_semi_diameter_mm")&&r["mechanical_semi_diameter_mm"]!=null){
                row.MechanicalSemiDiameterCell.MakeSolveFixed();
                row.MechanicalSemiDiameter=N(r["mechanical_semi_diameter_mm"]);
            }
            if(r.ContainsKey("coating"))row.Coating=Convert.ToString(r["coating"]);
            if(r.ContainsKey("tce")&&r["tce"]!=null)row.TCE=N(r["tce"]);
        }
        row.TypeData.IgnoreSurface=true;
    }
    static int FindSurface(ZOSAPI.IOpticalSystem s,string id)
    {
        for(int i=0;i<s.LDE.NumberOfSurfaces;i++)if(s.LDE.GetSurfaceAt(i).Comment==id)return i;
        throw new Exception("Missing native layout anchor: "+id);
    }
    // Restore the selected configuration's local transforms when its active poses still match.
    // The active rows always take their editable optical parameters from the current model.
    static void WriteNativeLayout(ZOSAPI.IOpticalSystem s,object[] rows,Dictionary<string,object> meta,string stop)
    {
        var breaks=Arr(meta["coordinate_breaks"]);var ignored=Arr(meta["ignored_surfaces"]);
        int count=rows.Length+breaks.Length+ignored.Length;
        while(s.LDE.NumberOfSurfaces<count)s.LDE.InsertNewSurfaceAt(s.LDE.NumberOfSurfaces-1);
        foreach(object item in breaks){
            var r=Obj(item);var row=s.LDE.GetSurfaceAt(Convert.ToInt32(r["native_surface"]));
            WriteCoordinateBreak(row,r);
        }
        foreach(object item in ignored){
            var r=Obj(item);var row=s.LDE.GetSurfaceAt(Convert.ToInt32(r["native_surface"]));
            WriteIgnored(s,row,r);
        }
        foreach(object item in rows){
            var r=Obj(item);var row=s.LDE.GetSurfaceAt(Convert.ToInt32(r["native_surface"]));
            if(Convert.ToString(r["id"])==stop)row.IsStop=true;
            WriteFace(s,row,r);
            if(!row.IsImage)row.Thickness=r["native_thickness_mm"]==null?Double.PositiveInfinity:N(r["native_thickness_mm"]);
        }
        s.LDE.GetSurfaceAt(Convert.ToInt32(meta["global_reference_surface"])).TypeData.IsGlobalCoordinateReference=true;
    }
    static ZOSAPI.Editors.LDE.SurfaceColumn Parameter(int i){return (ZOSAPI.Editors.LDE.SurfaceColumn)Enum.Parse(typeof(ZOSAPI.Editors.LDE.SurfaceColumn),"Par"+i);}
    static bool IsSymbolicObjectDisplay(int surface,double thickness,double semiDiameter)
    {
        // Only the infinite OBJECT's display extent is symbolic. This must
        // never authorize a nonfinite radius/index/aperture of a real face.
        return surface==0&&Double.IsPositiveInfinity(thickness)&&Double.IsPositiveInfinity(semiDiameter);
    }
    static void WriteAperture(ZOSAPI.Editors.LDE.ILDERow row,Dictionary<string,object> ap,object[] decenter=null)
    {
        string shape=Convert.ToString(ap["shape"]);string type=shape=="unbounded"?"None":shape=="rectangle"?"RectangularAperture":shape=="ellipse"?"EllipticalAperture":"CircularAperture";
        var setting=row.ApertureData.CreateApertureTypeSettings((ZOSAPI.Editors.LDE.SurfaceApertureTypes)Enum.Parse(typeof(ZOSAPI.Editors.LDE.SurfaceApertureTypes),type));
        if(type=="CircularAperture"){setting._S_CircularAperture.MinimumRadius=shape=="annular"?N(ap["inner_mm"])/2:0;setting._S_CircularAperture.MaximumRadius=N(ap["width_mm"])/2;}
        if(type=="RectangularAperture"){setting._S_RectangularAperture.XHalfWidth=N(ap["width_mm"])/2;setting._S_RectangularAperture.YHalfWidth=N(ap["height_mm"])/2;}
        if(type=="EllipticalAperture"){setting._S_EllipticalAperture.XHalfWidth=N(ap["width_mm"])/2;setting._S_EllipticalAperture.YHalfWidth=N(ap["height_mm"])/2;}
        if(decenter!=null){
            double dx=N(decenter[0]),dy=N(decenter[1]);
            if(type=="CircularAperture"){setting._S_CircularAperture.ApertureXDecenter=dx;setting._S_CircularAperture.ApertureYDecenter=dy;}
            if(type=="RectangularAperture"){setting._S_RectangularAperture.ApertureXDecenter=dx;setting._S_RectangularAperture.ApertureYDecenter=dy;}
            if(type=="EllipticalAperture"){setting._S_EllipticalAperture.ApertureXDecenter=dx;setting._S_EllipticalAperture.ApertureYDecenter=dy;}
        }
        if(!row.ApertureData.ChangeApertureTypeSettings(setting))throw new Exception("Aperture rejected at "+row.SurfaceNumber);
    }
    static double CleanZero(double v){return Math.Abs(v)<1e-13?0.0:v;}
    static double[,] MatrixFromEulerDeg(double rxDeg,double ryDeg,double rzDeg)
    {
        double ax=rxDeg*Math.PI/180.0,ay=ryDeg*Math.PI/180.0,az=rzDeg*Math.PI/180.0;
        double cx=Math.Cos(ax),sx=Math.Sin(ax),cy=Math.Cos(ay),sy=Math.Sin(ay),cz=Math.Cos(az),sz=Math.Sin(az);
        return new double[,]{
            {cy*cz, sx*sy*cz-cx*sz, cx*sy*cz+sx*sz},
            {cy*sz, sx*sy*sz+cx*cz, cx*sy*sz-sx*cz},
            {-sy,   sx*cy,          cx*cy}
        };
    }
    static double[] EulerDegFromMatrix(double a,double b,double c,double d,double e,double f,double g,double h,double j)
    {
        double cb=Math.Sqrt(a*a+d*d),rx,ry,rz;
        if(cb>1e-12){rx=Math.Atan2(h,j);ry=Math.Atan2(-g,cb);rz=Math.Atan2(d,a);}
        else{ry=g<0?Math.PI/2:-Math.PI/2;rx=Math.Atan2(-f,e);rz=0;}
        return new[]{CleanZero(rx*180.0/Math.PI),CleanZero(ry*180.0/Math.PI),CleanZero(rz*180.0/Math.PI)};
    }
    static double[] MulT(double[,] R,double[] v)
    {
        return new[]{R[0,0]*v[0]+R[1,0]*v[1]+R[2,0]*v[2],R[0,1]*v[0]+R[1,1]*v[1]+R[2,1]*v[2],R[0,2]*v[0]+R[1,2]*v[1]+R[2,2]*v[2]};
    }
    static double[,] MulTMat(double[,] A,double[,] B)
    {
        var C=new double[3,3];
        for(int i=0;i<3;i++)for(int k=0;k<3;k++){double s=0;for(int m=0;m<3;m++)s+=A[m,i]*B[m,k];C[i,k]=s;}
        return C;
    }
    static object ReadAperture(ZOSAPI.Editors.LDE.ILDERow row,out double decX,out double decY,bool ignored=false)
    {
        string type=row.ApertureData.CurrentType.ToString(),shape="unbounded";double width=row.SemiDiameter>0?2*row.SemiDiameter:1.0,height=width,inner=0;decX=0;decY=0;
        var ap=row.ApertureData.CurrentTypeSettings;
        if(type=="CircularAperture") {var a=ap._S_CircularAperture;inner=2*a.MinimumRadius;width=height=2*a.MaximumRadius;shape=inner>0?"annular":"circle";decX=a.ApertureXDecenter;decY=a.ApertureYDecenter;}
        else if(type=="RectangularAperture"){var a=ap._S_RectangularAperture;width=2*a.XHalfWidth;height=2*a.YHalfWidth;shape="rectangle";decX=a.ApertureXDecenter;decY=a.ApertureYDecenter;}
        else if(type=="EllipticalAperture"){var a=ap._S_EllipticalAperture;width=2*a.XHalfWidth;height=2*a.YHalfWidth;shape="ellipse";decX=a.ApertureXDecenter;decY=a.ApertureYDecenter;}
        else if(type=="FloatingAperture"){shape="circle";width=height=2*row.SemiDiameter;}
        else if(type!="None")throw new Exception("Unsupported aperture "+type+" at "+row.SurfaceNumber);
        if(!ignored&&(decX!=0||decY!=0)&&(!Double.IsInfinity(row.Radius)||row.Type!=ZOSAPI.Editors.LDE.SurfaceType.Standard))
            throw new Exception("Decentered aperture on curved surface "+row.SurfaceNumber+" is not supported by coaxial-sag OPE Aperture");
        return new { shape=shape,width_mm=D(width),height_mm=D(height),inner_mm=D(inner) };
    }
    static ZOSAPI.Editors.LDE.ILDERow InsertCoordBreak(ZOSAPI.IOpticalSystem s,int at,string comment,double dx,double dy,double rx,double ry,double rz,double thickness)
    {
        var cb=s.LDE.InsertNewSurfaceAt(at);
        cb.ChangeType(cb.GetSurfaceTypeSettings(ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak));
        cb.Comment=comment;
        var settings=(ZOSAPI.Editors.LDE.ISurfaceCoordinateBreak)cb.SurfaceData;
        settings.Decenter_X=dx;settings.Decenter_Y=dy;
        settings.TiltAbout_X=rx;settings.TiltAbout_Y=ry;settings.TiltAbout_Z=rz;
        cb.Thickness=thickness;
        return cb;
    }
    static void Build(ZOSAPI.IOpticalSystem s,Dictionary<string,object> e,string model)
    {
        var rows=Arr(e["rows"]);var config=Obj(e["configuration"]);var waves=Arr(e["wavelengths_nm"]);
        if(waves.Length>1){
            bool hasMultiWaveDiff=false;
            for(int i=0;i<rows.Length;i++){
                var r=Obj(rows[i]);string role=Convert.ToString(r["role"]);
                if(role=="mirror"||role=="image")continue;
                var idxArr=Arr(r["indices_after"]);
                string mModel=r.ContainsKey("material")&&r["material"]!=null?Convert.ToString(Obj(r["material"])["model"]):"constant";
                double n0=N(idxArr[0]);bool sameN=true;
                for(int w=1;w<idxArr.Length;w++)if(Math.Abs(N(idxArr[w])-n0)>1e-12)sameN=false;
                if(!sameN&&mModel!="catalog"&&mModel!="model_glass"){hasMultiWaveDiff=true;break;}
            }
            if(hasMultiWaveDiff)throw new Exception("Build multiwavelength Zemax model requires a catalog or model-glass dispersion law, or constant indices; export a sampled wavelength for other laws");
        }
        s.New(false);s.MakeSequential();s.SystemData.Units.LensUnits=ZOSAPI.SystemData.ZemaxSystemUnits.Millimeters;
        s.SystemData.Environment.AdjustIndexToEnvironment=false;
        while(s.SystemData.Wavelengths.NumberOfWavelengths>1)s.SystemData.Wavelengths.RemoveWavelength(s.SystemData.Wavelengths.NumberOfWavelengths);
        var meta=e.ContainsKey("metadata")&&e["metadata"]!=null?Obj(e["metadata"]):new Dictionary<string,object>();
        object[] waveWeights=meta.ContainsKey("wavelength_weights")?Arr(meta["wavelength_weights"]):meta.ContainsKey("native_wavelength_weights")?Arr(meta["native_wavelength_weights"]):null;
        for(int w=0;w<waves.Length;w++){
            var wRow=w==0?s.SystemData.Wavelengths.GetWavelength(1):s.SystemData.Wavelengths.AddWavelength(N(waves[w])/1000,1);
            wRow.Wavelength=N(waves[w])/1000;
            wRow.Weight=waveWeights!=null&&w<waveWeights.Length?N(waveWeights[w]):1.0;
        }
        int primary=meta.ContainsKey("native_primary_wavelength_index")?Convert.ToInt32(meta["native_primary_wavelength_index"]):1;
        s.SystemData.Wavelengths.GetWavelength(primary).MakePrimary();
        if(meta.ContainsKey("native_temperature_c"))s.SystemData.Environment.Temperature=N(meta["native_temperature_c"]);
        if(meta.ContainsKey("native_pressure"))s.SystemData.Environment.Pressure=N(meta["native_pressure"]);
        if(meta.ContainsKey("adjust_index_to_environment"))s.SystemData.Environment.AdjustIndexToEnvironment=(bool)meta["adjust_index_to_environment"];
        if(meta.ContainsKey("native_reference_opd"))s.SystemData.Advanced.ReferenceOPD=(ZOSAPI.SystemData.ReferenceOPDSetting)Enum.Parse(typeof(ZOSAPI.SystemData.ReferenceOPDSetting),Convert.ToString(meta["native_reference_opd"]));
        s.SystemData.Aperture.ApertureType=(ZOSAPI.SystemData.ZemaxApertureType)Enum.Parse(typeof(ZOSAPI.SystemData.ZemaxApertureType),Convert.ToString(config["aperture_type"]));
        if(Convert.ToString(config["aperture_type"])!="FloatByStopSize")s.SystemData.Aperture.ApertureValue=N(config["aperture_value"]);
        if(meta.ContainsKey("afocal_image_space")&&meta["afocal_image_space"] is bool)s.SystemData.Aperture.AFocalImageSpace=(bool)meta["afocal_image_space"];
        var fields=s.SystemData.Fields;fields.SetFieldType((ZOSAPI.SystemData.FieldType)Enum.Parse(typeof(ZOSAPI.SystemData.FieldType),Convert.ToString(config["field_type"])));
        fields.Normalization=(ZOSAPI.SystemData.FieldNormalizationType)Enum.Parse(typeof(ZOSAPI.SystemData.FieldNormalizationType),config.ContainsKey("field_normalization")?Convert.ToString(config["field_normalization"]):"Radial");
        while(fields.NumberOfFields>1)fields.RemoveField(fields.NumberOfFields);
        var fs=Arr(config["fields"]);
        for(int i=0;i<fs.Length;i++){var f=Obj(fs[i]);var target=i==0?fields.GetField(1):fields.AddField(0,0,1);target.X=N(f["x"]);target.Y=N(f["y"]);target.Weight=N(f["weight"]);}

        bool use3d=false;
        var posList=new double[rows.Length][];var rotList=new double[rows.Length][,];double zAcc=0;
        for(int i=0;i<rows.Length;i++){
            var r=Obj(rows[i]);
            if(r.ContainsKey("position_mm")&&r["position_mm"]!=null){var p=Arr(r["position_mm"]);posList[i]=new[]{N(p[0]),N(p[1]),N(p[2])};}
            else{posList[i]=new[]{0,0,zAcc};if(r["thickness_mm"]!=null)zAcc+=N(r["thickness_mm"]);}
            if(r.ContainsKey("rotation_deg")&&r["rotation_deg"]!=null){var rot=Arr(r["rotation_deg"]);rotList[i]=MatrixFromEulerDeg(N(rot[0]),N(rot[1]),N(rot[2]));}
            else rotList[i]=MatrixFromEulerDeg(0,0,0);
            if(i>0&&(Math.Abs(posList[i][0])+Math.Abs(posList[i][1])>1e-10||Math.Abs(rotList[i][0,0]-1)+Math.Abs(rotList[i][1,1]-1)+Math.Abs(rotList[i][2,2]-1)>1e-10))use3d=true;
            if(i==0&&(Math.Abs(rotList[0][0,0]-1)+Math.Abs(rotList[0][1,1]-1)+Math.Abs(rotList[0][2,2]-1)>1e-10))use3d=true;
            if(Convert.ToString(r["role"])=="mirror")use3d=true;
        }
        if(meta.ContainsKey("use_native_layout")&&(bool)meta["use_native_layout"]){
            WriteNativeLayout(s,rows,meta,Convert.ToString(config["stop_id"]));
        }else if(!use3d){
            while(s.LDE.NumberOfSurfaces<rows.Length)s.LDE.InsertNewSurfaceAt(s.LDE.NumberOfSurfaces-1);
            for(int i=0;i<rows.Length;i++)if(Convert.ToString(Obj(rows[i])["id"])==Convert.ToString(config["stop_id"]))s.LDE.GetSurfaceAt(i).IsStop=true;
            for(int i=0;i<rows.Length;i++){
                var r=Obj(rows[i]);var row=s.LDE.GetSurfaceAt(i);
                WriteFace(s,row,r);
                if(!row.IsImage)row.Thickness=r["thickness_mm"]==null?Double.PositiveInfinity:N(r["thickness_mm"]);
            }
        } else {
            while(s.LDE.NumberOfSurfaces<3)s.LDE.InsertNewSurfaceAt(s.LDE.NumberOfSurfaces-1);
            s.LDE.GetSurfaceAt(1).Comment="__PLACEHOLDER__";
            var objRow=s.LDE.GetSurfaceAt(0);var objR=Obj(rows[0]);
            objRow.Comment=Convert.ToString(objR["id"]);
            objRow.Thickness=objR["thickness_mm"]==null?Double.PositiveInfinity:N(objR["thickness_mm"]);
            WriteMaterial(s,objRow,objR);
            objRow.Coating=objR.ContainsKey("coating")&&objR["coating"]!=null?Convert.ToString(objR["coating"]).Trim():"";
            int ldeIdx=1;
            var curPos=posList[1];var curRot=rotList[0];ZOSAPI.Editors.LDE.ILDERow firstRealRow=null;
            if(Math.Abs(posList[1][0])+Math.Abs(posList[1][1])>1e-10)
                InsertCoordBreak(s,ldeIdx++,"CB_S1_SHIFT",posList[1][0],posList[1][1],0,0,0,0);
            for(int i=1;i<rows.Length;i++){
                var r=Obj(rows[i]);bool isImage=i==rows.Length-1;
                double[] dLoc=MulT(curRot,new[]{posList[i][0]-curPos[0],posList[i][1]-curPos[1],posList[i][2]-curPos[2]});
                if(i>1){
                    if(Math.Abs(dLoc[0])+Math.Abs(dLoc[1])>1e-10)InsertCoordBreak(s,ldeIdx++,"CB_DEC_"+r["id"],dLoc[0],dLoc[1],0,0,0,dLoc[2]);
                    else s.LDE.GetSurfaceAt(ldeIdx-1).Thickness=dLoc[2];
                    curPos=posList[i];
                }
                double[,] rel=MulTMat(curRot,rotList[i]);
                double[] euler=EulerDegFromMatrix(rel[0,0],rel[0,1],rel[0,2],rel[1,0],rel[1,1],rel[1,2],rel[2,0],rel[2,1],rel[2,2]);
                if(Math.Abs(euler[2])>1e-11)InsertCoordBreak(s,ldeIdx++,"CB_RZ_"+r["id"],0,0,0,0,euler[2],0);
                if(Math.Abs(euler[1])>1e-11)InsertCoordBreak(s,ldeIdx++,"CB_RY_"+r["id"],0,0,0,euler[1],0,0);
                if(Math.Abs(euler[0])>1e-11)InsertCoordBreak(s,ldeIdx++,"CB_RX_"+r["id"],0,0,euler[0],0,0,0);
                curRot=rotList[i];
                ZOSAPI.Editors.LDE.ILDERow row=isImage?s.LDE.GetSurfaceAt(s.LDE.NumberOfSurfaces-1):s.LDE.InsertNewSurfaceAt(ldeIdx);
                if(i==1)firstRealRow=row;
                if(!isImage)ldeIdx++;
                if(Convert.ToString(r["id"])==Convert.ToString(config["stop_id"]))row.IsStop=true;
                WriteFace(s,row,r);
                if(!isImage)row.Thickness=0;
            }
            for(int k=s.LDE.NumberOfSurfaces-2;k>=1;k--)if(s.LDE.GetSurfaceAt(k).Comment=="__PLACEHOLDER__")s.LDE.RemoveSurfaceAt(k);
            if(firstRealRow!=null)try{firstRealRow.TypeData.IsGlobalCoordinateReference=true;}catch{}
        }
        if(!(meta.ContainsKey("use_native_layout")&&(bool)meta["use_native_layout"])){
            if(meta.ContainsKey("ignored_row_anchors"))foreach(object item in Arr(meta["ignored_row_anchors"])){
                var r=Obj(item);int index=FindSurface(s,Convert.ToString(r["before_id"]));
                WriteIgnored(s,s.LDE.InsertNewSurfaceAt(index),r);
            }
            if(meta.ContainsKey("global_reference_id"))
                s.LDE.GetSurfaceAt(FindSurface(s,Convert.ToString(meta["global_reference_id"]))).TypeData.IsGlobalCoordinateReference=true;
        }
        s.SystemData.RayAiming.RayAiming=(ZOSAPI.SystemData.RayAimingMethod)Enum.Parse(typeof(ZOSAPI.SystemData.RayAimingMethod),Convert.ToString(config["ray_aiming"]));
        s.SystemData.RayAiming.UseRobustRayAiming=config.ContainsKey("robust_ray_aiming")&&(bool)config["robust_ray_aiming"];
        if(meta.ContainsKey("ope_export_notes")&&meta["ope_export_notes"]!=null){
            var noteArr=Arr(meta["ope_export_notes"]);
            var noteLines=new List<string>();
            foreach(object nl in noteArr)if(nl!=null)noteLines.Add(Convert.ToString(nl));
            s.SystemData.TitleNotes.Notes=String.Join("\r\n",noteLines.ToArray());
        }
        string upBeforeSave=s.UpdateStatus();
        if(!String.IsNullOrWhiteSpace(upBeforeSave)&&upBeforeSave.IndexOf("not defined",StringComparison.OrdinalIgnoreCase)>=0)
            throw new Exception("OpticStudio system update failed: "+upBeforeSave);
        s.SaveAs(model);if(!s.LoadFile(model,false))throw new Exception("OpticStudio failed to reopen saved model: "+model);
        string upAfterLoad=s.UpdateStatus();
        if(!String.IsNullOrWhiteSpace(upAfterLoad)&&upAfterLoad.IndexOf("not defined",StringComparison.OrdinalIgnoreCase)>=0)
            throw new Exception("OpticStudio system update failed: "+upAfterLoad);
        Stage("MODEL_SAVED_AND_REOPENED");
    }
    static double[] ReflectVec(double[] k,double[] n)
    {
        double kn=k[0]*n[0]+k[1]*n[1]+k[2]*n[2];
        return new[]{k[0]-2*kn*n[0],k[1]-2*kn*n[1],k[2]-2*kn*n[2]};
    }
    static double[] SnellVec(double[] k,double[] n,double n1,double n2)
    {
        if(Math.Abs(n1-n2)<1e-13)return k;
        double kn=k[0]*n[0]+k[1]*n[1]+k[2]*n[2];
        double sign=kn>0?-1.0:1.0;
        double[] na={n[0]*sign,n[1]*sign,n[2]*sign};
        double eta=n1/n2,ci=-(k[0]*na[0]+k[1]*na[1]+k[2]*na[2]),q=1-eta*eta*(1-ci*ci);
        if(q<0)return ReflectVec(k,n);
        double f=eta*ci-Math.Sqrt(q);
        return new[]{eta*k[0]+f*na[0],eta*k[1]+f*na[1],eta*k[2]+f*na[2]};
    }
    static List<object> ReadChiefLaunches(ZOSAPI.IOpticalSystem s)
    {
        var result=new List<object>();
        if(!Double.IsInfinity(s.LDE.GetSurfaceAt(0).Thickness))return result;
        var fields=s.SystemData.Fields;double xmax=0,ymax=0,rmax=0;
        for(int i=1;i<=fields.NumberOfFields;i++){
            var f=fields.GetField(i);if(f.Ignore)continue;
            xmax=Math.Max(xmax,Math.Abs(f.X));ymax=Math.Max(ymax,Math.Abs(f.Y));rmax=Math.Max(rmax,Math.Sqrt(f.X*f.X+f.Y*f.Y));
        }
        bool rectangular=fields.Normalization.ToString()=="Rectangular";
        double sx=Math.Max(1e-30,rectangular?xmax:rmax),sy=Math.Max(1e-30,rectangular?ymax:rmax);
        var tool=s.Tools.OpenBatchRayTrace();
        try{
            int index=0;
            for(int i=1;i<=fields.NumberOfFields;i++){
                var f=fields.GetField(i);if(f.Ignore)continue;
                for(int w=1;w<=s.SystemData.Wavelengths.NumberOfWavelengths;w++){
                    double x,y,z,l,m,n;
                    if(!tool.GetDirectFieldCoordinates(w,ZOSAPI.Tools.RayTrace.RaysType.Real,f.X/sx,f.Y/sy,0,0,out x,out y,out z,out l,out m,out n))
                        throw new Exception("Native pupil center unavailable at field "+i+" wavelength "+w);
                    result.Add(new { field=index,wavelength_nm=s.SystemData.Wavelengths.GetWavelength(w).Wavelength*1000,
                        position_mm=new[]{x,y,z},direction=new[]{l,m,n} });
                }
                index++;
            }
        }finally{tool.Close();}
        return result;
    }
    static Dictionary<string,object> Extract(ZOSAPI.IOpticalSystem s,string file)
    {
        if(s.SystemData.Units.LensUnits!=ZOSAPI.SystemData.ZemaxSystemUnits.Millimeters)throw new Exception("Convert lens units to mm explicitly before interchange");
        int count=s.SystemData.Wavelengths.NumberOfWavelengths;var waves=new List<string>();var weights=new List<string>();int primary=1;
        for(int w=1;w<=count;w++){var wave=s.SystemData.Wavelengths.GetWavelength(w);waves.Add(D(wave.Wavelength*1000));weights.Add(D(wave.Weight));if(wave.IsPrimary)primary=w;}
        int globalReference=1;
        var activeRaw=new List<int>();var ignoredInfo=new List<object>();var breakInfo=new List<object>();
        for(int i=0;i<s.LDE.NumberOfSurfaces;i++){
            var r=s.LDE.GetSurfaceAt(i);
            string cid=String.IsNullOrWhiteSpace(r.Comment)?"S"+i:r.Comment;
            if(r.TypeData.IsGlobalCoordinateReference)globalReference=i;
            if(r.TypeData.IgnoreSurface){
                ignoredInfo.Add(ReadIgnored(r,cid));continue;
            }
            if(r.Type==ZOSAPI.Editors.LDE.SurfaceType.CoordinateBreak){
                breakInfo.Add(ReadCoordinateBreak(r,cid));
                continue;
            }
            if(r.Type!=ZOSAPI.Editors.LDE.SurfaceType.Standard&&r.Type!=ZOSAPI.Editors.LDE.SurfaceType.EvenAspheric)throw new Exception("Unsupported surface type "+r.Type+" at "+i+"; no substitution");
            activeRaw.Add(i);
        }
        bool nonCoaxial=ignoredInfo.Count>0||breakInfo.Count>0;
        var posArr=new double[activeRaw.Count][];var rotArr=new double[activeRaw.Count][];var zAxisArr=new double[activeRaw.Count][];
        for(int idx=0;idx<activeRaw.Count;idx++){
            int i=activeRaw[idx];var r=s.LDE.GetSurfaceAt(i);
            double a,b,c,d,e,f,g,h,j,x,y,z;
            s.LDE.GetGlobalMatrix(i,out a,out b,out c,out d,out e,out f,out g,out h,out j,out x,out y,out z);
            double decX=0,decY=0;
            if(idx>0)ReadAperture(r,out decX,out decY);
            if(Math.Abs(decX)+Math.Abs(decY)>1e-12){x+=a*decX+b*decY;y+=d*decX+e*decY;z+=g*decX+h*decY;}
            if(idx==0){
                posArr[0]=new[]{0.0,0.0,0.0};
                rotArr[0]=EulerDegFromMatrix(a,b,c,d,e,f,g,h,j);
                zAxisArr[0]=new[]{c,f,j};
                if(Math.Abs(a-1)+Math.Abs(e-1)+Math.Abs(j-1)+Math.Abs(b)+Math.Abs(c)+Math.Abs(d)+Math.Abs(f)+Math.Abs(g)+Math.Abs(h)>1e-10)nonCoaxial=true;
            }
            else{
                posArr[idx]=new[]{CleanZero(x),CleanZero(y),CleanZero(z)};
                rotArr[idx]=EulerDegFromMatrix(a,b,c,d,e,f,g,h,j);
                zAxisArr[idx]=new[]{c,f,j};
                if(Math.Abs(x)+Math.Abs(y)+Math.Abs(a-1)+Math.Abs(e-1)+Math.Abs(j-1)+Math.Abs(b)+Math.Abs(c)+Math.Abs(d)+Math.Abs(f)+Math.Abs(g)+Math.Abs(h)>1e-10)nonCoaxial=true;
            }
            if(String.Equals(r.Material,"MIRROR",StringComparison.OrdinalIgnoreCase))nonCoaxial=true;
        }
        if(activeRaw.Count>=2){
            var s0=s.LDE.GetSurfaceAt(activeRaw[0]);
            if(!Double.IsInfinity(s0.Thickness))posArr[0]=new[]{CleanZero(posArr[1][0]-s0.Thickness*zAxisArr[0][0]),CleanZero(posArr[1][1]-s0.Thickness*zAxisArr[0][1]),CleanZero(posArr[1][2]-s0.Thickness*zAxisArr[0][2])};
            else posArr[0]=new[]{posArr[1][0],posArr[1][1],posArr[1][2]};
        }
        var rows=new List<object>();double[] previous=null;bool replay=nonCoaxial;
        double[] kNom=activeRaw.Count>=2?new[]{zAxisArr[0][0],zAxisArr[0][1],zAxisArr[0][2]}:new[]{0.0,0.0,1.0};
        for(int idx=0;idx<activeRaw.Count;idx++){
            int i=activeRaw[idx];var r=s.LDE.GetSurfaceAt(i);
            bool symbolicObjectDisplay=IsSymbolicObjectDisplay(i,r.Thickness,r.SemiDiameter);
            double[] rawIndices=new double[count];s.LDE.GetIndex(i,count,rawIndices);
            int parity=rawIndices[0]<0?-1:1;
            double[] indices=new double[count];var nativeIndex=new List<string>();
            for(int w=0;w<count;w++){indices[w]=Math.Abs(rawIndices[w]);nativeIndex.Add(D(indices[w]));}
            bool same=idx>0;for(int w=0;idx>0&&w<count;w++)same=same&&Math.Abs(indices[w]-previous[w])<1e-13;
            bool isMirror=String.Equals(r.Material,"MIRROR",StringComparison.OrdinalIgnoreCase);
            string role=idx==0?"object":r.IsImage?"image":isMirror?"mirror":same&&Double.IsInfinity(r.Radius)?"reference":"refract";
            var indexList=new List<string>();foreach(double n in (r.IsImage||isMirror)?previous:indices)indexList.Add(D(n));
            var terms=ReadEvenTerms(r);
            string id=String.IsNullOrWhiteSpace(r.Comment)?"S"+i:r.Comment;
            double decX=0,decY=0;object apObj=symbolicObjectDisplay?(object)new {shape="unbounded",width_mm="1",height_mm="1",inner_mm="0"}:ReadAperture(r,out decX,out decY);
            if(Math.Abs(decX)+Math.Abs(decY)>1e-12)replay=false;
            bool isVirtual=false;
            if(idx>=2){
                double[] dp={posArr[idx][0]-posArr[idx-1][0],posArr[idx][1]-posArr[idx-1][1],posArr[idx][2]-posArr[idx-1][2]};
                double proj=dp[0]*kNom[0]+dp[1]*kNom[1]+dp[2]*kNom[2];
                if(role!="reference"&&proj<-1e-6)isVirtual=true;
            }
            if(idx>=1){
                double nBefore=previous!=null?previous[0]:indices[0],nAfter=isMirror?nBefore:indices[0];
                if(isMirror)kNom=ReflectVec(kNom,zAxisArr[idx]);
                else if(role=="refract"&&Math.Abs(nBefore-nAfter)>1e-13)kNom=SnellVec(kNom,zAxisArr[idx],nBefore,nAfter);
            }
            string thickStr;
            if(r.IsImage)thickStr="0";
            else if(idx==0)thickStr=Double.IsInfinity(r.Thickness)?null:D(r.Thickness);
            else if(!nonCoaxial)thickStr=D(r.Thickness);
            else{
                double[] dp={posArr[idx+1][0]-posArr[idx][0],posArr[idx+1][1]-posArr[idx][1],posArr[idx+1][2]-posArr[idx][2]};
                thickStr=D(CleanZero(dp[0]*zAxisArr[idx][0]+dp[1]*zAxisArr[idx][1]+dp[2]*zAxisArr[idx][2]));
            }
            var rowDict=new Dictionary<string,object>{
                {"number",idx},{"native_surface",i},{"id",id},{"role",role},
                {"surface_type",r.Type==ZOSAPI.Editors.LDE.SurfaceType.Standard?"standard":"even_asphere"},
                {"radius_mm",Double.IsInfinity(r.Radius)?"0":D(r.Radius)},{"conic",D(r.Conic)},
                {"thickness_mm",thickStr},
                // Exchange v1 keeps finite display dimensions even for an
                // unbounded aperture. Preserve the native +Infinity in an
                // explicit annotation rather than treating zero as a stop.
                {"semi_diameter_mm",symbolicObjectDisplay?"0":D(r.SemiDiameter)},{"even_coefficients",terms},
                {"aperture",apObj},
                {"indices_after",indexList},
                {"native_object_display_semi_diameter_mm",idx==0?(symbolicObjectDisplay?null:(object)D(r.SemiDiameter)):null},
                {"native_object_display_semi_diameter_infinite",symbolicObjectDisplay},
                {"material",ReadMaterial(r)},
                {"native_semi_diameter_solve",r.SemiDiameterCell.Solve.ToString()},
                {"native_aperture_decenter_mm",new[]{decX,decY}},
                {"native_aperture_type",r.ApertureData.CurrentType.ToString()},
                {"native_terminal_indices",r.IsImage?nativeIndex:null},
                {"native_radius_solve",r.RadiusCell.Solve.ToString()},
                {"native_conic_solve",r.ConicCell.Solve.ToString()},
                {"native_thickness_solve",r.ThicknessCell.Solve.ToString()}
            };
            if(!String.IsNullOrWhiteSpace(r.Coating))rowDict["coating"]=r.Coating.Trim();
            if(nonCoaxial){
                rowDict["position_mm"]=posArr[idx];
                rowDict["rotation_deg"]=rotArr[idx];
                rowDict["parity"]=parity;
                rowDict["virtual_propagation"]=isVirtual;
                rowDict["native_thickness_mm"]=Double.IsInfinity(r.Thickness)?null:D(r.Thickness);
            }
            rows.Add(rowDict);
            previous=(r.IsImage||isMirror)?previous:indices;
        }
        var fields=new List<object>();for(int i=1;i<=s.SystemData.Fields.NumberOfFields;i++){var f=s.SystemData.Fields.GetField(i);if(f.Ignore)continue;fields.Add(new { x=D(f.X),y=D(f.Y),weight=D(f.Weight),vdx=D(f.VDX),vdy=D(f.VDY),vcx=D(f.VCX),vcy=D(f.VCY),van=D(f.VAN) });}
        if(fields.Count==0)for(int i=1;i<=s.SystemData.Fields.NumberOfFields;i++){var f=s.SystemData.Fields.GetField(i);fields.Add(new { x=D(f.X),y=D(f.Y),weight=D(f.Weight),vdx=D(f.VDX),vdy=D(f.VDY),vcx=D(f.VCX),vcy=D(f.VCY),van=D(f.VAN) });}
        double ef,pw,rw,ih,mag;s.LDE.GetFirstOrderData(out ef,out pw,out rw,out ih,out mag);
        ZOSAPI.SystemData.ZemaxApertureType pat;ZOSAPI.Editors.LDE.PupilApodizationType pap;double pav,epd,epp,xpd,xpp,paf;
        s.LDE.GetPupil(out pat,out pav,out epd,out epp,out xpd,out xpp,out pap,out paf);
        var stopRow=s.LDE.GetSurfaceAt(s.LDE.StopSurface);
        var nativeNotes=new List<string>();
        string rawNotes=s.SystemData.TitleNotes.Notes;
        if(!String.IsNullOrWhiteSpace(rawNotes)){
            foreach(string nl in rawNotes.Split(new[]{"\r\n","\n","\r"},StringSplitOptions.RemoveEmptyEntries)){
                if(!String.IsNullOrWhiteSpace(nl))nativeNotes.Add(nl.Trim());
            }
        }
        var metaDict=new Dictionary<string,object>{
                {"image_medium_policy","inherit_previous"},{"native_efl_mm",Safe(ef)},{"native_paraxial_magnification",Safe(mag)},
                {"native_entrance_pupil_diameter_mm",Safe(epd)},{"native_entrance_pupil_position_from_surface1_mm",Safe(epp)},
                {"native_exit_pupil_diameter_mm",Safe(xpd)},{"native_exit_pupil_position_from_image_mm",Safe(xpp)},
                {"native_reference_opd",s.SystemData.Advanced.ReferenceOPD.ToString()},
                {"afocal_image_space",s.SystemData.Aperture.AFocalImageSpace},
                {"native_primary_wavelength_index",primary},{"native_wavelength_weights",weights},
                {"native_temperature_c",s.SystemData.Environment.Temperature},{"native_pressure",s.SystemData.Environment.Pressure},
                {"adjust_index_to_environment",s.SystemData.Environment.AdjustIndexToEnvironment},{"status",s.GetCurrentStatus()},
                {"native_chief_launch",ReadChiefLaunches(s)},{"use_native_layout",replay},{"global_reference_surface",globalReference},{"non_coaxial",nonCoaxial},{"ignored_surfaces",ignoredInfo},{"coordinate_breaks",breakInfo},
                {"material_policy","Exact indices sampled at declared wavelengths; not an inferred dispersion model"} };
        if(nativeNotes.Count>0)metaDict["native_notes"]=nativeNotes;
        return new Dictionary<string,object>{
            {"schema_version","ope-lens-exchange-v1"},{"name",Path.GetFileNameWithoutExtension(file)},
            {"units",new { length="mm",wavelength="nm",asphere="mm powers" }},{"wavelengths_nm",waves},
            {"configuration",new Dictionary<string,object>{
                {"stop_id",String.IsNullOrWhiteSpace(stopRow.Comment)?"S"+s.LDE.StopSurface:stopRow.Comment},
                {"aperture_type",s.SystemData.Aperture.ApertureType.ToString()},{"aperture_value",D(s.SystemData.Aperture.ApertureValue)},
                {"field_type",s.SystemData.Fields.GetFieldType().ToString()},{"field_normalization",s.SystemData.Fields.Normalization.ToString()},{"fields",fields},
                {"ray_aiming",s.SystemData.RayAiming.RayAiming.ToString()},{"robust_ray_aiming",s.SystemData.RayAiming.UseRobustRayAiming},
                {"active_configuration",s.MCE.CurrentConfiguration},{"total_configurations",s.MCE.NumberOfConfigurations} }},
            {"rows",rows},
            {"source",new { kind="Zemax ZOS-API readback",file_name=Path.GetFileName(file) }},
            {"metadata",metaDict} };
    }
    static double[,] ExitCoordinates(ZOSAPI.IOpticalSystem s,object[] samples,double pupilZ)
    {
        // Independent native shooting map: trace to IMAGE, then extrapolate the
        // outgoing ray to the declared (possibly virtual) fixed exit plane.
        int last=s.LDE.NumberOfSurfaces-1;double a,b,c,d,e,f,g,h,j,x0,y0,z0;
        s.LDE.GetGlobalMatrix(last,out a,out b,out c,out d,out e,out f,out g,out h,out j,out x0,out y0,out z0);
        // ZOS global matrices start at S1; exchange coordinates start at the
        // finite object plane. GetDirectFieldCoordinates uses that object frame.
        double objectGap=s.LDE.GetSurfaceAt(0).Thickness;
        if(!Double.IsInfinity(objectGap))z0+=objectGap;
        var tool=s.Tools.OpenBatchRayTrace();var result=new double[samples.Length,2];
        try{
            var batch=tool.CreateNormUnpol(samples.Length,ZOSAPI.Tools.RayTrace.RaysType.Real,last);
            foreach(object v in samples){var r=Obj(v);batch.AddRay(1,N(r["hx"]),N(r["hy"]),N(r["px"]),N(r["py"]),ZOSAPI.Tools.RayTrace.OPDMode.None);}
            tool.RunAndWaitForCompletion();if(!batch.StartReadingResults())throw new Exception("No aiming results");
            int number,error,vig,k=0;double x,y,z,l,m,n,nx,ny,nz,opl,intensity;
            while(batch.ReadNextResult(out number,out error,out vig,out x,out y,out z,out l,out m,out n,out nx,out ny,out nz,out opl,out intensity)){
                if(number!=k+1||error!=0||Math.Abs(n)<1e-10)throw new Exception("Native fixed-pupil aiming ray failed");
                double t=(pupilZ-z0-z)/n;result[k,0]=x+x0+t*l;result[k,1]=y+y0+t*m;k++;
            }if(k!=samples.Length)throw new Exception("Incomplete aiming results");
        }finally{tool.Close();}return result;
    }
    static void AimSamples(ZOSAPI.IOpticalSystem s,string output,object[] samples,Dictionary<string,object> setting)
    {
        // The outer shooting problem already fixes real physical exit points.
        // Disable nested built-in aiming to avoid a second moving-pupil solve.
        s.SystemData.RayAiming.RayAiming=ZOSAPI.SystemData.RayAimingMethod.Off;s.UpdateStatus();
        // Convert saved nominal source slopes to Off-mode normalized seeds.
        // The finite-object Off launch map is affine in slopes. Starting from
        // Real-mode pupil coordinates directly can send high-NA rays astray.
        var seedTool=s.Tools.OpenBatchRayTrace();
        try{foreach(object v in samples){var r=Obj(v);if(!r.ContainsKey("seed_slope_x"))continue;
            double[] sx=new double[3],sy=new double[3];double eps=1e-4;
            for(int q=0;q<3;q++){double x,y,seedZ,l,m,n;
                if(!seedTool.GetDirectFieldCoordinates(1,ZOSAPI.Tools.RayTrace.RaysType.Real,N(r["hx"]),N(r["hy"]),q==1?eps:0,q==2?eps:0,out x,out y,out seedZ,out l,out m,out n))throw new Exception("Cannot initialize native shooting coordinates");
                sx[q]=l/n;sy[q]=m/n;
            }
            double a=(sx[1]-sx[0])/eps,b=(sx[2]-sx[0])/eps,c=(sy[1]-sy[0])/eps,d=(sy[2]-sy[0])/eps,det=a*d-b*c;
            if(Math.Abs(det)<1e-15)throw new Exception("Singular native launch map");
            double tx=N(r["seed_slope_x"])-sx[0],ty=N(r["seed_slope_y"])-sy[0];
            r["px"]=(d*tx-b*ty)/det;r["py"]=(a*ty-c*tx)/det;
        }}finally{seedTool.Close();}
        double z=N(setting["z_mm"]),tol=N(setting["tolerance_mm"]),maximum=0;int iteration;
        for(iteration=0;iteration<12;iteration++){
            var xy=ExitCoordinates(s,samples,z);maximum=0;
            for(int i=0;i<samples.Length;i++){var r=Obj(samples[i]);double dx=xy[i,0]-N(r["target_x_mm"]),dy=xy[i,1]-N(r["target_y_mm"]);maximum=Math.Max(maximum,Math.Sqrt(dx*dx+dy*dy));}
            if(maximum<tol)break;
            double eps=2e-6;object[] probes=new object[samples.Length*4];
            for(int i=0;i<samples.Length;i++)for(int q=0;q<4;q++){
                var r=new Dictionary<string,object>(Obj(samples[i]));string key=q<2?"px":"py";r[key]=N(r[key])+(q%2==0?eps:-eps);probes[4*i+q]=r;
            }
            var p=ExitCoordinates(s,probes,z);
            for(int i=0;i<samples.Length;i++){
                var r=Obj(samples[i]);double j00=(p[4*i,0]-p[4*i+1,0])/(2*eps),j10=(p[4*i,1]-p[4*i+1,1])/(2*eps);
                double j01=(p[4*i+2,0]-p[4*i+3,0])/(2*eps),j11=(p[4*i+2,1]-p[4*i+3,1])/(2*eps),det=j00*j11-j01*j10;
                if(Math.Abs(det)<1e-10)throw new Exception("Singular native aiming Jacobian");
                double dx=xy[i,0]-N(r["target_x_mm"]),dy=xy[i,1]-N(r["target_y_mm"]);
                double sx=(j11*dx-j01*dy)/det,sy=(-j10*dx+j00*dy)/det,scale=Math.Max(1,Math.Sqrt(sx*sx+sy*sy)/.05);
                r["px"]=N(r["px"])-sx/scale;r["py"]=N(r["py"])-sy/scale;
            }
        }
        if(maximum>=tol)throw new Exception("Native fixed-pupil aiming did not converge: "+D(maximum));
        Save(output,"aiming.json",new {iterations=iteration,max_error_mm=maximum,pupil_z_mm=z,samples=samples,builtin_ray_aiming="Off during independent outer shooting",
            definition="Native normalized-pupil shooting to unchanged physical exit-plane coordinates"});
        Stage("FIXED_PUPIL_AIMED");
    }
    static void Trace(ZOSAPI.IOpticalSystem s,string output,object[] samples,int[] nativeSurfaces)
    {
        var tool=s.Tools.OpenBatchRayTrace();
        try {using(var w=new StreamWriter(Path.Combine(output,"sources.csv"),false,new System.Text.UTF8Encoding(false))){
            w.WriteLine("id,ok,x_mm,y_mm,z_mm,L,M,N");
            foreach(object v in samples){var r=Obj(v);int wv=r.ContainsKey("wave")?Convert.ToInt32(r["wave"]):1;double x,y,z,l,m,n;bool ok=tool.GetDirectFieldCoordinates(wv,ZOSAPI.Tools.RayTrace.RaysType.Real,N(r["hx"]),N(r["hy"]),N(r["px"]),N(r["py"]),out x,out y,out z,out l,out m,out n);Csv(w,new double[]{N(r["id"]),ok?1:0,x,y,z,l,m,n});}
        }}finally{tool.Close();}
        using(var w=new StreamWriter(Path.Combine(output,"rays.csv"),false,new System.Text.UTF8Encoding(false))){
            w.WriteLine("surface,id,error,vignette,x_mm,y_mm,z_local_mm,L,M,N,opl_mm,intensity");
            for(int idx=0;idx<nativeSurfaces.Length;idx++){
                int to=nativeSurfaces[idx];int outSurf=idx+1;
                tool=s.Tools.OpenBatchRayTrace();try{
                    var batch=tool.CreateNormUnpol(samples.Length,ZOSAPI.Tools.RayTrace.RaysType.Real,to);
                    foreach(object v in samples){var r=Obj(v);int wv=r.ContainsKey("wave")?Convert.ToInt32(r["wave"]):1;if(!batch.AddRay(wv,N(r["hx"]),N(r["hy"]),N(r["px"]),N(r["py"]),ZOSAPI.Tools.RayTrace.OPDMode.None))throw new Exception("AddRay failed");}
                    tool.RunAndWaitForCompletion();if(!batch.StartReadingResults())throw new Exception("No native ray results");
                    int number,error,vig,k=0;double x,y,z,l,m,n,nx,ny,nz,opl,intensity;
                    while(batch.ReadNextResult(out number,out error,out vig,out x,out y,out z,out l,out m,out n,out nx,out ny,out nz,out opl,out intensity)){
                        if(number!=k+1)throw new Exception("Native ray order changed");Csv(w,new double[]{outSurf,N(Obj(samples[k])["id"]),error,vig,x,y,z,l,m,n,opl,intensity});k++;
                    }if(k!=samples.Length)throw new Exception("Missing native ray results");
                }finally{tool.Close();}
            }
        }
        tool=s.Tools.OpenBatchRayTrace();try{
            var batch=tool.CreateNormUnpol(samples.Length,ZOSAPI.Tools.RayTrace.RaysType.Real,s.LDE.NumberOfSurfaces-1);
            foreach(object v in samples){var r=Obj(v);int wv=r.ContainsKey("wave")?Convert.ToInt32(r["wave"]):1;if(!batch.AddRay(wv,N(r["hx"]),N(r["hy"]),N(r["px"]),N(r["py"]),ZOSAPI.Tools.RayTrace.OPDMode.CurrentAndChief))throw new Exception("OPD AddRay failed");}
            tool.RunAndWaitForCompletion();if(!batch.StartReadingResults())throw new Exception("No native wavefront results");
            using(var w=new StreamWriter(Path.Combine(output,"wavefront.csv"),false,new System.Text.UTF8Encoding(false))){
                w.WriteLine("id,error,vignette,opd_waves");int number,error,vig,k=0;double x,y,z,l,m,n,nx,ny,nz,opd,intensity;
                while(batch.ReadNextResult(out number,out error,out vig,out x,out y,out z,out l,out m,out n,out nx,out ny,out nz,out opd,out intensity)){
                    Csv(w,new double[]{N(Obj(samples[k])["id"]),error,vig,opd});k++;
                }if(k!=samples.Length)throw new Exception("Missing native OPD results");
            }
        }finally{tool.Close();}
        Stage("NATIVE_TRACE_DONE");
    }
    static void SetNscMaterial(ZOSAPI.IOpticalSystem s,ZOSAPI.Editors.NCE.INCERow row,Dictionary<string,object> mat)
    {
        row.MaterialCell.MakeSolveFixed();
        if(mat==null){row.Material="";return;}
        string kind=mat.ContainsKey("kind")?Convert.ToString(mat["kind"]):"air";
        if(kind=="air"){row.Material="";return;}
        if(kind=="mirror"){row.Material="MIRROR";return;}
        if(kind=="absorb"){row.Material="ABSORB";return;}
        if(kind=="catalog"){
            string cat=mat.ContainsKey("catalog")&&mat["catalog"]!=null?Convert.ToString(mat["catalog"]).Trim():"";
            if(cat!=""&&!s.SystemData.MaterialCatalogs.IsCatalogInUse(cat)&&!s.SystemData.MaterialCatalogs.AddCatalog(cat))
                throw new Exception("NSC material catalog unavailable: "+cat);
            row.Material=Convert.ToString(mat["name"]);
            return;
        }
        if(kind=="model_glass"){
            var solve=row.MaterialCell.CreateSolveType(ZOSAPI.Editors.SolveType.MaterialModel);
            var glass=solve._S_MaterialModel;
            glass.IndexNd=N(mat["nd"]);
            glass.AbbeVd=mat.ContainsKey("vd")?N(mat["vd"]):0.0;
            glass.dPgF=mat.ContainsKey("dpgf")?N(mat["dpgf"]):0.0;
            row.MaterialCell.SetSolveData(solve);
            return;
        }
        throw new Exception("Unsupported NSC material kind: "+kind);
    }
    static void SetNscFaceCoatings(ZOSAPI.Editors.NCE.INCERow row,Dictionary<string,object> coats)
    {
        if(coats==null||coats.Count==0)return;
        var cs=row.CoatScatterData;
        if(cs==null||!cs.IsCoatScatterAvailable)return;
        for(int f=0;f<cs.NumberOfFaces;f++){
            var fd=cs.GetFaceData(f);
            if(fd==null||!fd.IsValid||fd.IsReadOnly)continue;
            string fname=fd.FaceName??"";
            foreach(var kv in coats){
                string k=kv.Key;
                string val=kv.Value==null?"":Convert.ToString(kv.Value).Trim();
                if(String.Equals(k,"All",StringComparison.OrdinalIgnoreCase)||
                   fname.IndexOf(k,StringComparison.OrdinalIgnoreCase)>=0){
                    fd.Coating=val;
                }
            }
        }
    }
    static void SaveCsvMatrix(string path,double[,] mat)
    {
        int rows=mat.GetLength(0),cols=mat.GetLength(1);
        using(var sw=new StreamWriter(path,false,new System.Text.UTF8Encoding(false))){
            for(int r=0;r<rows;r++){
                for(int c=0;c<cols;c++){if(c>0)sw.Write(',');sw.Write(D(mat[r,c]));}
                sw.WriteLine();
            }
        }
    }
    static List<object> ReadNscTable(ZOSAPI.IOpticalSystem s)
    {
        var list=new List<object>();
        var nce=s.NCE;
        for(int i=1;i<=nce.NumberOfObjects;i++){
            var r=nce.GetObjectAt(i);
            var faces=new List<object>();
            var cs=r.CoatScatterData;
            if(cs!=null&&cs.IsCoatScatterAvailable){
                for(int f=0;f<cs.NumberOfFaces;f++){
                    var fd=cs.GetFaceData(f);
                    if(fd!=null&&fd.IsValid)faces.Add(new Dictionary<string,object>{{"index",f},{"name",fd.FaceName},{"coating",fd.Coating}});
                }
            }
            list.Add(new Dictionary<string,object>{
                {"object_number",i},{"type_name",r.TypeName},{"comment",r.Comment},{"material",r.Material},
                {"position_mm",new[]{r.XPosition,r.YPosition,r.ZPosition}},
                {"tilt_xyz_deg",new[]{r.TiltAboutX,r.TiltAboutY,r.TiltAboutZ}},
                {"faces",faces}
            });
        }
        return list;
    }
    static void BuildNsc(ZOSAPI.IOpticalSystem s,Dictionary<string,object> request,string modelPath,string output)
    {
        var spec=Obj(request["nsc_spec"]);
        s.New(false);
        if(!s.MakeNonSequential())throw new Exception("Failed to switch OpticStudio system to Non-Sequential mode");
        s.SystemData.TitleNotes.Title=spec.ContainsKey("name")?Convert.ToString(spec["name"]):"OPE NSC Export";

        var cats=s.SystemData.MaterialCatalogs;
        if(spec.ContainsKey("glass_catalogs")&&spec["glass_catalogs"]!=null){
            foreach(object cv in Arr(spec["glass_catalogs"])){
                string cn=Convert.ToString(cv).Trim();
                if(cn!=""&&!cats.IsCatalogInUse(cn))cats.AddCatalog(cn);
            }
        }

        // Wavelengths
        var waves=Arr(spec["wavelengths_nm"]);
        var weights=spec.ContainsKey("wavelength_weights")&&spec["wavelength_weights"]!=null?Arr(spec["wavelength_weights"]):null;
        var wData=s.SystemData.Wavelengths;
        while(wData.NumberOfWavelengths>1)wData.RemoveWavelength(wData.NumberOfWavelengths);
        for(int wi=0;wi<waves.Length;wi++){
            double wUm=N(waves[wi])/1000.0;
            double wt=(weights!=null&&wi<weights.Length)?N(weights[wi]):1.0;
            if(wi==0){var w1=wData.GetWavelength(1);w1.Wavelength=wUm;w1.Weight=wt;}
            else wData.AddWavelength(wUm,wt);
        }
        int priW=spec.ContainsKey("primary_wavelength_index")?Convert.ToInt32(spec["primary_wavelength_index"]):1;
        if(priW>=1&&priW<=wData.NumberOfWavelengths)wData.GetWavelength(priW).MakePrimary();

        // Polarization
        var polSpec=Obj(spec["polarization"]);
        var pol=s.SystemData.Polarization;
        pol.Unpolarized=Convert.ToBoolean(polSpec["unpolarized"]);
        pol.Jx=N(polSpec["jx"]);pol.Jy=N(polSpec["jy"]);
        pol.XPhase=N(polSpec["x_phase_deg"]);pol.YPhase=N(polSpec["y_phase_deg"]);
        pol.ConvertThinFilmPhaseToRayEquivalent=Convert.ToBoolean(polSpec["convert_thin_film_phase"]);

        // Non-sequential trace limits
        var nsdSpec=Obj(spec["nsc_settings"]);
        var nsd=s.SystemData.NonSequentialData;
        nsd.MaximumIntersectionsPerRay=Convert.ToInt32(nsdSpec["max_intersections_per_ray"]);
        nsd.MaximumSegmentsPerRay=Convert.ToInt32(nsdSpec["max_segments_per_ray"]);
        nsd.MinimumRelativeRayIntensity=N(nsdSpec["min_relative_ray_intensity"]);
        nsd.MinimumAbsoluteRayIntensity=N(nsdSpec["min_absolute_ray_intensity"]);
        nsd.SimpleRaySplitting=Convert.ToBoolean(nsdSpec["simple_ray_splitting"]);
        nsd.GlueDistanceInLensUnits=N(nsdSpec["glue_distance_mm"]);

        var nce=s.NCE;
        var objSpecs=Arr(spec["objects"]);
        var detectorObjNums=new List<int>();
        var detectorMeta=new Dictionary<int,Dictionary<string,object>>();

        for(int idx=0;idx<objSpecs.Length;idx++){
            var o=Obj(objSpecs[idx]);
            var row=(idx==0)?nce.GetObjectAt(1):nce.AddObject();
            string oType=Convert.ToString(o["nsc_type"]);
            var zType=(ZOSAPI.Editors.NCE.ObjectType)Enum.Parse(typeof(ZOSAPI.Editors.NCE.ObjectType),oType);
            if(!row.ChangeType(row.GetObjectTypeSettings(zType)))throw new Exception("NSC object ChangeType rejected: "+oType);
            row.Comment=Convert.ToString(o["comment"]);
            var pos=Arr(o["position_mm"]);
            var tilt=Arr(o["tilt_xyz_deg"]);
            row.XPosition=N(pos[0]);row.YPosition=N(pos[1]);row.ZPosition=N(pos[2]);
            row.TiltAboutX=N(tilt[0]);row.TiltAboutY=N(tilt[1]);row.TiltAboutZ=N(tilt[2]);
            var p=Obj(o["parameters"]);

            if(oType=="SourceRectangle"||oType=="SourceEllipse"||oType=="SourcePoint"){
                if(oType=="SourceRectangle"){
                    var sr=(ZOSAPI.Editors.NCE.IObjectSourceRectangle)row.ObjectData;
                    sr.XHalfWidth=N(p["x_half_width_mm"]);sr.YHalfWidth=N(p["y_half_width_mm"]);sr.SourceDistance=N(p["source_distance_mm"]);
                }else if(oType=="SourceEllipse"){
                    var se=(ZOSAPI.Editors.NCE.IObjectSourceEllipse)row.ObjectData;
                    se.XHalfWidth=N(p["x_half_width_mm"]);se.YHalfWidth=N(p["y_half_width_mm"]);se.SourceDistance=N(p["source_distance_mm"]);
                }else{
                    var sp=(ZOSAPI.Editors.NCE.IObjectSourcePoint)row.ObjectData;
                    sp.ConeAngle=N(p["cone_angle_deg"]);
                }
                var sc=(ZOSAPI.Editors.NCE.IObjectSources)row.ObjectData;
                sc.NumberOfLayoutRays=Convert.ToInt32(p["layout_rays"]);
                sc.NumberOfAnalysisRays=Convert.ToInt32(p["analysis_rays"]);
                sc.Power=N(p["power"]);
                sc.WaveNumber=Convert.ToInt32(p["wave_number"]);
                var sd=row.SourcesData;
                var spol=Obj(p["polarization"]);
                sd.RandomPolarization=Convert.ToBoolean(spol["unpolarized"]);
                sd.Jx=N(spol["jx"]);sd.Jy=N(spol["jy"]);
                sd.XPhase=N(spol["x_phase_deg"]);sd.YPhase=N(spol["y_phase_deg"]);
                sd.CoherenceLength=N(p["coherence_length_mm"]);
                string sm=Convert.ToString(p["sampling_method"]);
                sd.SamplingMethod=String.Equals(sm,"Random",StringComparison.OrdinalIgnoreCase)?ZOSAPI.Editors.NCE.SourceSamplingMethod.Random:ZOSAPI.Editors.NCE.SourceSamplingMethod.Sobol;
            }else if(oType=="StandardLens"){
                var sl=(ZOSAPI.Editors.NCE.IObjectStandardLens)row.ObjectData;
                sl.Radius1=N(p["radius1_mm"]);sl.Conic1=N(p["conic1"]);sl.Clear1=N(p["clear1_mm"]);sl.Edge1=N(p["edge1_mm"]);
                sl.Thickness=N(p["thickness_mm"]);
                sl.Radius2=N(p["radius2_mm"]);sl.Conic2=N(p["conic2"]);sl.Clear2=N(p["clear2_mm"]);sl.Edge2=N(p["edge2_mm"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="EvenAsphereLens"){
                var ea=(ZOSAPI.Editors.NCE.IObjectEvenAsphereLens)row.ObjectData;
                ea.Radius1=N(p["radius1_mm"]);ea.Conic1=N(p["conic1"]);ea.Clear1=N(p["clear1_mm"]);ea.Edge1=N(p["edge1_mm"]);
                ea.Thickness=N(p["thickness_mm"]);
                ea.Radius2=N(p["radius2_mm"]);ea.Conic2=N(p["conic2"]);ea.Clear2=N(p["clear2_mm"]);ea.Edge2=N(p["edge2_mm"]);
                var a1=Arr(p["asphere1_r4_to_r16"]);var a2=Arr(p["asphere2_r4_to_r16"]);
                ea.Coeff1OnRPower2=0.0;ea.Coeff1OnRPower4=N(a1[0]);ea.Coeff1OnRPower6=N(a1[1]);ea.Coeff1OnRPower8=N(a1[2]);
                ea.Coeff1OnRPower10=N(a1[3]);ea.Coeff1OnRPower12=N(a1[4]);ea.Coeff1OnRPower14=N(a1[5]);ea.Coeff1OnRPower16=N(a1[6]);
                ea.Coeff2OnRPower2=0.0;ea.Coeff2OnRPower4=N(a2[0]);ea.Coeff2OnRPower6=N(a2[1]);ea.Coeff2OnRPower8=N(a2[2]);
                ea.Coeff2OnRPower10=N(a2[3]);ea.Coeff2OnRPower12=N(a2[4]);ea.Coeff2OnRPower14=N(a2[5]);ea.Coeff2OnRPower16=N(a2[6]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="CylinderVolume"){
                var cv=(ZOSAPI.Editors.NCE.IObjectCylinderVolume)row.ObjectData;
                cv.FrontR=N(p["front_r_mm"]);cv.BackR=N(p["back_r_mm"]);cv.ZLength=N(p["z_length_mm"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="Cylinder2Volume"){
                var c2=(ZOSAPI.Editors.NCE.IObjectCylinder2Volume)row.ObjectData;
                c2.RadiusA=N(p["radius_a_mm"]);c2.ZLength=N(p["z_length_mm"]);
                c2.FrontAngleAlongX=N(p["front_angle_x_deg"]);c2.FrontAngleAlongY=N(p["front_angle_y_deg"]);
                c2.BackAngleAlongX=N(p["back_angle_x_deg"]);c2.BackAngleAlongY=N(p["back_angle_y_deg"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="RectangularVolume"){
                var rv=(ZOSAPI.Editors.NCE.IObjectRectangularVolume)row.ObjectData;
                rv.X1HalfWidth=N(p["x1_half_width_mm"]);rv.Y1HalfWidth=N(p["y1_half_width_mm"]);rv.ZLength=N(p["z_length_mm"]);
                rv.X2HalfWidth=N(p["x2_half_width_mm"]);rv.Y2HalfWidth=N(p["y2_half_width_mm"]);
                rv.FrontXAngle=N(p["front_x_angle_deg"]);rv.FrontYAngle=N(p["front_y_angle_deg"]);
                rv.RearXAngle=N(p["rear_x_angle_deg"]);rv.RearYAngle=N(p["rear_y_angle_deg"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="StandardSurface"){
                var ss=(ZOSAPI.Editors.NCE.IObjectStandardSurface)row.ObjectData;
                ss.Radius=N(p["radius_mm"]);ss.Conic=N(p["conic"]);
                ss.MaxAperture=N(p["max_aperture_mm"]);ss.MinAperture=N(p["min_aperture_mm"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                SetNscFaceCoatings(row,Obj(o["face_coatings"]));
            }else if(oType=="DetectorRectangle"){
                var dr=(ZOSAPI.Editors.NCE.IObjectDetectorRectangle)row.ObjectData;
                dr.XHalfWidth=N(p["x_half_width_mm"]);dr.YHalfWidth=N(p["y_half_width_mm"]);
                dr.NumberXPixels=Convert.ToInt32(p["pixels_x"]);dr.NumberYPixels=Convert.ToInt32(p["pixels_y"]);
                dr.DataType=Convert.ToInt32(p["data_type"]);dr.Color=Convert.ToInt32(p["color"]);
                dr.FrontOnly=Convert.ToInt32(p["front_only"]);dr.Polarization=Convert.ToInt32(p["polarization"]);
                SetNscMaterial(s,row,Obj(o["material"]));
                detectorObjNums.Add(row.ObjectNumber);
                detectorMeta[row.ObjectNumber]=o;
            }else{
                throw new Exception("Unsupported NSC object type in bridge: "+oType);
            }
        }

        s.UpdateStatus();
        s.SaveAs(modelPath);
        if(!s.LoadFile(modelPath,false))throw new Exception("Saved NSC ZMX failed reopen check: "+modelPath);
        Save(output,"nsc_readback.json",new { objects=ReadNscTable(s) });
        Stage("NSC_READBACK_DONE");

        bool doTrace=request.ContainsKey("trace_nsc")&&Convert.ToBoolean(request["trace_nsc"]);
        bool doZrd=request.ContainsKey("zrd_summary")&&Convert.ToBoolean(request["zrd_summary"]);
        if(doTrace||doZrd){
            var sw=System.Diagnostics.Stopwatch.StartNew();
            var rt=s.Tools.OpenNSCRayTrace();
            rt.ClearDetectors(0);
            rt.SplitNSCRays=Convert.ToBoolean(nsdSpec["split_nsc_rays"]);
            rt.ScatterNSCRays=false;
            rt.UsePolarization=Convert.ToBoolean(nsdSpec["use_polarization"]);
            rt.IgnoreErrors=true;
            string zrdFile="ope_nsc_trace.ZRD";
            if(doZrd){
                rt.SaveRays=true;rt.SaveRaysFile=zrdFile;
                rt.ZRDFormat=ZOSAPI.Tools.RayTrace.ZRDFormatType.UncompressedFullData;
            }
            rt.RunAndWaitForCompletion();
            sw.Stop();
            bool ok=rt.Succeeded;string err=rt.ErrorMessage;
            rt.Close();
            if(!ok)throw new Exception("NSC Ray Trace failed: "+err);
            s.SaveAs(modelPath);

            var detResults=new List<object>();
            bool exportCsv=request.ContainsKey("export_detector_csv")&&Convert.ToBoolean(request["export_detector_csv"]);
            var nceCur=s.NCE;
            foreach(int dnum in detectorObjNums){
                double[,] inc=nceCur.GetAllDetectorDataSafe(dnum,0);
                double[,] cohP=nceCur.GetAllCoherentDataSafe(dnum,ZOSAPI.Editors.NCE.DetectorDataType.Power);
                double[,] cohR=nceCur.GetAllCoherentDataSafe(dnum,ZOSAPI.Editors.NCE.DetectorDataType.Real);
                double[,] cohI=nceCur.GetAllCoherentDataSafe(dnum,ZOSAPI.Editors.NCE.DetectorDataType.Imaginary);
                double sumInc=0,sumCoh=0,maxCoh=0;int nz=0;
                for(int r=0;r<inc.GetLength(0);r++)for(int c=0;c<inc.GetLength(1);c++){
                    sumInc+=inc[r,c];sumCoh+=cohP[r,c];if(cohP[r,c]>maxCoh)maxCoh=cohP[r,c];if(inc[r,c]>0)nz++;
                }
                string sid=Convert.ToString(Arr(detectorMeta[dnum]["source_ids"])[0]);
                var rec=new Dictionary<string,object>{
                    {"object_number",dnum},{"detector_id",sid},{"rows",inc.GetLength(0)},{"cols",inc.GetLength(1)},
                    {"nonzero_pixels",nz},{"sum_incoherent_power",sumInc},{"sum_coherent_power",sumCoh},{"max_coherent_pixel_power",maxCoh}
                };
                if(exportCsv){
                    SaveCsvMatrix(Path.Combine(output,sid+"_incoh_power.csv"),inc);
                    SaveCsvMatrix(Path.Combine(output,sid+"_coh_power.csv"),cohP);
                    SaveCsvMatrix(Path.Combine(output,sid+"_coh_real.csv"),cohR);
                    SaveCsvMatrix(Path.Combine(output,sid+"_coh_imag.csv"),cohI);
                }
                detResults.Add(rec);
            }
            Save(output,"nsc_trace.json",new { succeeded=ok,elapsed_s=sw.Elapsed.TotalSeconds,detectors=detResults });
            Stage("NSC_TRACE_DONE");

            if(doZrd&&detectorObjNums.Count>0){
                int targetDet=detectorObjNums[detectorObjNums.Count-1];
                var dSpec=detectorMeta[targetDet];
                int dFrontOnly=Convert.ToInt32(Obj(dSpec["parameters"])["front_only"]);
                var dTilt=Arr(dSpec["tilt_xyz_deg"]);
                double dtx=N(dTilt[0])*Math.PI/180.0,dty=N(dTilt[1])*Math.PI/180.0;
                double dnx=Math.Sin(dty),dny=-Math.Sin(dtx)*Math.Cos(dty),dnz=Math.Cos(dtx)*Math.Cos(dty);
                string zrdPath=Path.Combine(Path.GetDirectoryName(modelPath),zrdFile);
                var zrd=s.Tools.OpenRayDatabaseReader();
                zrd.ZRDFile=zrdPath;
                zrd.RunAndWaitForCompletion();
                var res=zrd.GetResults();
                int launched=0;double totPow=0.0;
                var routeStats=new Dictionary<string,Dictionary<string,object>>();
                while(res.ReadNextRay()){
                    launched++;
                    int nSeg=res.NumSegments;
                    var sObj=new int[nSeg+2];var sFace=new int[nSeg+2];var sPar=new int[nSeg+2];var sOpl=new double[nSeg+2];
                    int sIdx=-1;
                    while(res.ReadNextRaySegment()){
                        sIdx++;
                        if(sIdx<sObj.Length){sObj[sIdx]=res.HitObject;sFace[sIdx]=res.HitFace;sPar[sIdx]=res.SegmentParent;sOpl[sIdx]=res.OpticalPathLU;}
                        if(res.HitObject==targetDet){
                            if(dFrontOnly==1&&(res.L*dnx+res.M*dny+res.N*dnz)<=0.0)continue;
                            var chain=new List<string>();double cumOpl=0.0;int cur=sIdx,guard=0;
                            while(cur>0&&cur<sObj.Length&&guard++<200){
                                cumOpl+=sOpl[cur];
                                chain.Add(String.Format(CultureInfo.InvariantCulture,"O{0}f{1}",sObj[cur],sFace[cur]));
                                cur=sPar[cur];
                            }
                            chain.Reverse();
                            string rkey=String.Join("->",chain.ToArray());
                            totPow+=res.Intensity;
                            Dictionary<string,object> st;
                            if(!routeStats.TryGetValue(rkey,out st)){
                                st=new Dictionary<string,object>{
                                    {"route",rkey},{"hits",0},{"sum_intensity",0.0},
                                    {"sample_cum_opl_mm",cumOpl},
                                    {"sample_pos_mm",new[]{res.X,res.Y,res.Z}},
                                    {"sample_dir",new[]{res.L,res.M,res.N}},
                                    {"sample_phase_ex_rad",Math.Atan2(res.EXI,res.EXR)},
                                    {"sample_phase_at_rad",res.PhaseAt}
                                };
                                routeStats[rkey]=st;
                            }
                            st["hits"]=Convert.ToInt32(st["hits"])+1;
                            st["sum_intensity"]=N(st["sum_intensity"])+res.Intensity;
                        }
                    }
                }
                zrd.Close();
                var sorted=new List<Dictionary<string,object>>(routeStats.Values);
                sorted.Sort(delegate(Dictionary<string,object> a,Dictionary<string,object> b){return N(b["sum_intensity"]).CompareTo(N(a["sum_intensity"]));});
                var topRoutes=new List<object>();
                for(int ri=0;ri<sorted.Count&&ri<50;ri++){
                    var st=sorted[ri];
                    st["power_share"]=totPow>0?N(st["sum_intensity"])/totPow:0.0;
                    topRoutes.Add(st);
                }
                Save(output,"nsc_zrd_routes.json",new { detector_object=targetDet,launched_rays=launched,total_routes=sorted.Count,total_detected_power=totPow,routes=topRoutes });
                Stage("NSC_ZRD_DONE");
            }
        }
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static int Run(string output)
    {
        Directory.SetCurrentDirectory(output);var request=Obj(Json.DeserializeObject(File.ReadAllText("request.json")));
        if(!ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize(Install))throw new Exception("Zemax initialization failed");
        var connection=new ZOSAPI.ZOSAPI_Connection();ZOSAPI.IZOSAPI_Application app=null;
        try{
            app=connection.CreateNewApplication();if(app==null||!app.IsValidLicenseForAPI)throw new Exception("No valid API license");
            Save(output,"connection.json",new { valid_license=app.IsValidLicenseForAPI,own_standalone_instance=true,version=app.ZOSMajorVersion+"."+app.ZOSMinorVersion+"."+app.ZOSSPVersion });
            var s=app.PrimarySystem;string model=Convert.ToString(request["model_path"]);
            string op=Convert.ToString(request["operation"]);
            if(op=="build_nsc"){BuildNsc(s,request,model,output);return 0;}
            if(op=="build")Build(s,Obj(request["exchange"]),model);
            else{
                if(!s.LoadFile(model,false))throw new Exception("OpticStudio failed to load model (check COAT/GLAS catalog definitions): "+model);
                if(request.ContainsKey("config")&&request["config"]!=null){
                    int cfg=Convert.ToInt32(request["config"]);
                    if(cfg<1||cfg>s.MCE.NumberOfConfigurations)throw new Exception("Zemax configuration "+cfg+" out of range 1.."+s.MCE.NumberOfConfigurations);
                    s.MCE.SetCurrentConfiguration(cfg);
                }
                string loadStatus=s.UpdateStatus();
                if(!String.IsNullOrWhiteSpace(loadStatus)&&loadStatus.IndexOf("not defined",StringComparison.OrdinalIgnoreCase)>=0)
                    throw new Exception("OpticStudio system update failed: "+loadStatus);
            }
            if(request.ContainsKey("samples")){
                var sArr=Arr(request["samples"]);
                int priWave=(sArr.Length>0&&Obj(sArr[0]).ContainsKey("wave")&&Obj(sArr[0])["wave"]!=null)?Convert.ToInt32(Obj(sArr[0])["wave"]):1;
                if(priWave>=1&&priWave<=s.SystemData.Wavelengths.NumberOfWavelengths){s.SystemData.Wavelengths.GetWavelength(priWave).MakePrimary();s.UpdateStatus();}
            }
            var ex=Extract(s,model);
            Save(output,"exchange.json",ex);Stage("EXCHANGE_READ_BACK");
            if(request.ContainsKey("samples")){
                var samples=Arr(request["samples"]);
                var rowList=(List<object>)ex["rows"];
                var nativeSurfaces=new int[rowList.Count-1];
                for(int ri=1;ri<rowList.Count;ri++)nativeSurfaces[ri-1]=Convert.ToInt32(Obj(rowList[ri])["native_surface"]);
                if(request.ContainsKey("fixed_pupil")&&request["fixed_pupil"]!=null)AimSamples(s,output,samples,Obj(request["fixed_pupil"]));
                Trace(s,output,samples,nativeSurfaces);
            }
            return 0;
        }finally{if(app!=null){app.CloseApplication();Stage("OWN_APPLICATION_CLOSED");}}
    }
}
