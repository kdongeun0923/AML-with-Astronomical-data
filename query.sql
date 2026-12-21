-- SDSS DR16 SkyServer query: 50,000 random objects with clean photometry and a reliable spectrum
-- run at https://skyserver.sdss.org/dr16/en/tools/search/sql.aspx and download as CSV
SELECT TOP 50000
    p.objID, p.ra, p.dec,
    p.u, p.g, p.r, p.i, p.z,
    p.psfMag_r,                               -- r magnitude measured as if the object were a point
    s.class, s.z AS redshift
FROM SpecObj AS s
JOIN PhotoObj AS p ON p.objID = s.bestObjID   -- link the spectrum and the image of the same object
WHERE s.zWarning = 0                          -- only reliable spectrum results
  AND s.sciencePrimary = 1                    -- one main spectrum per object, no duplicates
  AND p.clean = 1                             -- only clean photometry
  AND s.class IN ('STAR', 'GALAXY', 'QSO')
ORDER BY NEWID()                              -- shuffle first, so the sample is random
